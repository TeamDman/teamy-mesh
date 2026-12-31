//! Agglomerate adjacent, nearly coplanar triangles into bounded patches.
//! A long row of tied edges can require one mutual-minimum PEC round per
//! edge. Here the ordering is fixed once. Every pass visits each edge once.
use super::normal_cone::NormalCone;
use super::stretch::area;
use super::uv_layout::Coordinates;
use crate::asset::dot;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use std::mem::swap;
use teamy_cancellation::CancellationScope;

fn root(labels: &mut [usize], mut i: usize) -> usize {
    while labels[i] != i {
        labels[i] = labels[labels[i]];
        i = labels[i];
    }
    i
}
pub(super) fn partition(
    normals: &[[f32; 3]],
    pairs: &[[usize; 2]],
    cancel: &CancellationScope,
) -> Result<Vec<usize>> {
    let mut cones: Vec<_> = normals
        .iter()
        .map(|&axis| NormalCone { axis, radius: 0. })
        .collect();
    let mut count = vec![1_usize; normals.len()];
    let mut labels: Vec<_> = (0..normals.len()).collect();
    let mut queue = Vec::with_capacity(pairs.len());
    for (i, &[a, b]) in pairs.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let similarity = dot(normals[a], normals[b]).clamp(-1., 1.);
        // The positive IEEE encoding is monotone over the full [0,2] range.
        queue.push(((1. - similarity).to_bits(), u32::try_from(i)?));
    }
    queue.sort_unstable();
    for cutoff in [0.18, 0.48, 0.88] {
        for (j, &(_, edge)) in queue.iter().enumerate() {
            if j.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let [mut left, mut right] = pairs[edge as usize].map(|i| root(&mut labels, i));
            if left == right || count[left] + count[right] > 4096 {
                continue;
            }
            if count[left] < count[right] {
                swap(&mut left, &mut right);
            }
            let merged = cones[left].combine(cones[right]);
            if merged.radius <= cutoff {
                labels[right] = left;
                count[left] += count[right];
                cones[left] = merged;
            }
        }
    }
    for i in 0..labels.len() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        labels[i] = root(&mut labels, i);
    }
    Ok(labels)
}

/// Preserve even sub-texel faces. A covariance plane is ill-conditioned for
/// a single narrow triangle. Lay its longest edge on the horizontal axis,
/// so packing can represent the altitude independently of the base length.
#[expect(
    clippy::cast_possible_truncation,
    reason = "The input vertices are f32. Check both packed spans before use."
)]
pub(super) fn single(points: [[f32; 3]; 3]) -> Result<Coordinates> {
    let xyz = points.map(|p| p.map(f64::from));
    let vector = |i: usize, j: usize| from_fn::<_, 3, _>(|k| xyz[j][k] - xyz[i][k]);
    let length = |i: usize| vector(i, (i + 1) % 3).map(|x| x * x).iter().sum::<f64>();
    let first = (1..3).fold(0, |i, j| if length(j) > length(i) { j } else { i });
    let second = (first + 1) % 3;
    let third = (first + 2) % 3;
    let base = length(first).sqrt();
    let height = 2. * area(xyz) / base;
    let tangent = vector(first, second);
    let side = vector(first, third);
    let along = (0..3).map(|k| tangent[k] * side[k]).sum::<f64>() / base;
    let mut out = [[0.0_f32; 2]; 3];
    out[second][0] = base as f32;
    out[third] = [along as f32, height as f32];
    ensure!(
        out[second][0] > 0. && out[third][1] > 0. && out.iter().flatten().all(|x| x.is_finite()),
        "A face has no representable area"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn preserve_tiny_nonzero_faces_in_each_orientation() -> Result<()> {
        let mut tiny = [[0., 0., 0.], [0., 1e-4, 0.], [0., 5e-5, 1e-9]];
        for _ in 0..3 {
            let [a, b, c] = single(tiny)?;
            let twice = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            assert!((twice - 1e-13).abs() < 1e-19);
            tiny.rotate_left(1);
        }
        let _ = single([[1., 1., 1.]; 3]).expect_err("reject exactly degenerate faces");
        Ok(())
    }

    #[test]
    fn coplanar_ties_are_bounded_and_do_not_merge_opposite_surfaces() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let mut normals = vec![[0., 0., 1.]; 8192];
            normals.push([0., 0., -1.]);
            let pairs: Vec<_> = (0..8192).map(|i| [i, i + 1]).collect();
            let labels = partition(&normals, &pairs, &cancel)?;
            assert_eq!(labels[0], labels[4095]);
            assert_ne!(labels[4095], labels[4096]);
            assert_ne!(labels[8191], labels[8192]);
            Ok(())
        })
    }
}
