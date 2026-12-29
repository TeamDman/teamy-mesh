//! Cluster one sample per four-cell block and offset direction, then apply
//! a fixed seed-zero perturbation. These samples affect only surface fitting.
//! Source noise and user-controlled generation seeds do not change here.
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use std::collections::BTreeMap;
use teamy_cancellation::CancellationScope;

// For the qualified 4090 grid, one 256-thread block for each 256
// components until 128 SMs × 1536 threads. The second group of lanes is
// needed only beyond this count. All supported requests fit a single draw.
const LANES: u32 = 196_608;
const MAX_SITES: usize = 120_000;

/// Philox4x32-10, seed and counter zero, one subsequence per logical thread.
/// The returned four integer words correspond to the four stride positions.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Philox separates the low and high halves of each 64-bit product"
)]
fn words(lane: u32) -> [u32; 4] {
    let mut state = [0, 0, lane, 0];
    let mut key = [0_u32, 0];
    for _ in 0..10 {
        let even = u64::from(state[0]) * 0xd251_1f53;
        let odd = u64::from(state[2]) * 0xcd9e_8d57;
        state = [
            (odd >> 32) as u32 ^ state[1] ^ key[0],
            odd as u32,
            (even >> 32) as u32 ^ state[3] ^ key[1],
            even as u32,
        ];
        key[0] = key[0].wrapping_add(0x9e37_79b9);
        key[1] = key[1].wrapping_add(0xbb67_ae85);
    }
    state
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Uniform float32 sampling intentionally rounds the integer before scaling"
)]
fn sample(index: u32) -> f32 {
    let word = words(index % LANES)[(index / LANES) as usize];
    let unit = (word as f32 + 0.5) * (1. / 4_294_967_296.);
    if unit.to_bits() == 1_f32.to_bits() {
        0.
    } else {
        unit
    }
}

pub(super) fn perturb(
    points: &[[f32; 3]],
    pitch: f32,
    cancel: &CancellationScope,
) -> Result<Vec<[f64; 3]>> {
    ensure!(points.len() <= MAX_SITES, "Excessive shell samples");
    let mut output = Vec::with_capacity(points.len());
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Round the scalar once at the float32 tensor boundary"
    )]
    let amplitude = (1e-3 * f64::from(pitch)) as f32;
    let mut component = 0;
    for (i, point) in points.iter().enumerate() {
        if i.is_multiple_of(2048) {
            cancel.bail_if_cancelled()?;
        }
        output.push(point.map(|x| {
            let shift = (sample(component) * 2. - 1.) * amplitude;
            component += 1;
            f64::from(x + shift)
        }));
    }
    Ok(output)
}

pub(super) fn group(
    points: &[[f32; 3]],
    pitch: f32,
    mut query: impl FnMut(usize, [f32; 3]) -> Result<[f32; 3]>,
    cancel: &CancellationScope,
) -> Result<Vec<[f32; 3]>> {
    let mut groups = BTreeMap::new();
    let block_size = 4. * pitch;
    ensure!(block_size >= 0.007, "Unsupported shell pitch");
    for (i, &position) in points.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.bail_if_cancelled()?;
        }
        let closest = query(i, position)?;
        let offset: [f32; 3] = from_fn(|j| position[j] - closest[j]);
        let axis = (1..3).fold(0, |best, k| {
            if offset[k].abs() > offset[best].abs() {
                k
            } else {
                best
            }
        });
        let facing = 2 * axis + usize::from(offset[axis] < 0.);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Coordinates inside the checked mesh frame and block size at least 0.007"
        )]
        let cell = position.map(|v| (v / block_size).floor() as i32);
        groups.entry((cell, facing)).or_insert(position);
        ensure!(
            groups.len() <= MAX_SITES,
            "Solid contour exceeds 120000 sites. Reduce the remesh grid"
        );
    }
    cancel.bail_if_cancelled()?;
    Ok(groups.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn philox_counts_subsequences_then_stride_positions() {
        assert_eq!(
            words(0),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(words(1)[0], 0x8445_15e1);
        assert_eq!(words(LANES - 1)[0], 0x1321_9b1e);
        assert_eq!(sample(0).to_bits(), 0.399_046_48_f32.to_bits());
        assert_eq!(sample(2).to_bits(), 0.024_930_386_f32.to_bits());
        assert_eq!(sample(LANES).to_bits(), 0x3f61_69c6);
    }

    #[test]
    fn groups_are_sorted_keep_first_and_separate_the_two_sides() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let points = [
                [0.015, 0., 0.],
                [0.02, 0., 0.],
                [-0.01, 0., 0.],
                [0.025, 0., 0.],
            ];
            let result = group(
                &points,
                0.01,
                |i, _| Ok(if i == 1 { [0.03, 0., 0.] } else { [0.; 3] }),
                &scope,
            )?;
            assert_eq!(
                result.iter().map(|v| v[0].to_bits()).collect::<Vec<_>>(),
                [points[2], points[0], points[1]].map(|v| v[0].to_bits())
            );
            let next = perturb(&result, 0.01, &scope)?;
            assert!(
                result
                    .iter()
                    .flatten()
                    .zip(next.iter().flatten())
                    .all(|(v, j)| (f64::from(*v) - j).abs() <= 1.001e-5)
            );
            Ok(())
        })
    }
}
