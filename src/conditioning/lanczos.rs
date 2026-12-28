//! Separable, scale-aware Lanczos-3. Pillow's 8-bit path quantizes normalized
//! weights to signed Q22, rounding and clamping after *each* pass. In particular,
//! the reference first resizes RGB and alpha independently, without premultiplication.
use eyre::Result;
use eyre::ensure;
use std::f64::consts::PI;
use teamy_cancellation::CancellationScope;

const UNIT: i64 = 1 << 22;

fn sinc(t: f64) -> f64 {
    if t == 0. {
        1.
    } else {
        let x = t * PI;
        x.sin() / x
    }
}

struct Weights {
    start: usize,
    taps: Vec<i64>,
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "All axis lengths are bounded by the 4096-pixel input limit. Negative starts clip to zero. Normalized Q22 weights fit i64."
)]
fn axis(input: usize, output: usize) -> Vec<Weights> {
    let step = input as f64 / output as f64;
    let width = step.max(1.);
    let radius = 3. * width;
    (0..output)
        .map(|i| {
            let center = (i as f64 + 0.5) * step;
            let start = (center - radius + 0.5) as usize;
            let end = input.min((center + radius + 0.5) as usize);
            let values = (start..end)
                .map(|j| {
                    let distance = (j as f64 - center + 0.5) * width.recip();
                    if (-3.0..3.0).contains(&distance) {
                        sinc(distance) * sinc(distance / 3.)
                    } else {
                        0.
                    }
                })
                .collect::<Vec<_>>();
            let sum = values.iter().sum::<f64>();
            let taps = values
                .into_iter()
                .map(|v| (v / sum * UNIT as f64).round() as i64)
                .collect();
            Weights { start, taps }
        })
        .collect()
}

impl Weights {
    #[expect(
        clippy::cast_sign_loss,
        reason = "The output of both filter passes is explicitly clamped to one byte."
    )]
    fn sample<const N: usize>(&self, data: &[[u8; N]], offset: usize, stride: usize) -> [u8; N] {
        let mut accum = [UNIT / 2; N];
        let mut index = offset + self.start * stride;
        for &coefficient in &self.taps {
            for (sum, &value) in accum.iter_mut().zip(&data[index]) {
                *sum += coefficient * i64::from(value);
            }
            index += stride;
        }
        accum.map(|val| (val >> 22).clamp(0, 255) as u8)
    }
}

pub(super) fn resize<const N: usize>(
    data: &[[u8; N]],
    from: [usize; 2],
    to: [usize; 2],
    cancel: &CancellationScope,
) -> Result<Vec<[u8; N]>> {
    let [w, h] = from;
    let [out_w, out_h] = to;
    ensure!(
        from.into_iter()
            .chain(to)
            .all(|side| (1..=4096).contains(&side))
            && w * h == data.len(),
        "Invalid resampling dimensions"
    );
    cancel.bail_if_cancelled()?;
    let mut horizontal = Vec::with_capacity(out_w * h);
    let columns = axis(w, out_w);
    for y in 0..h {
        cancel.bail_if_cancelled()?;
        horizontal.extend(columns.iter().map(|weights| weights.sample(data, w * y, 1)));
    }
    if h == out_h {
        return Ok(horizontal);
    }
    let mut output = Vec::with_capacity(out_w * out_h);
    for weights in axis(h, out_h) {
        cancel.bail_if_cancelled()?;
        output.extend((0..out_w).map(|x| weights.sample(&horizontal, x, out_w)));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn identity_solid_and_cancelled() {
        CancellationToken::new()
            .with_scope(|scope| -> Result<()> {
                let row = [[0], [30], [180], [255]];
                assert_eq!(resize(&row, [4, 1], [4, 1], &scope)?, row);
                assert_eq!(
                    resize(&[[45, 8, 7]; 63], [9, 7], [13, 2], &scope)?,
                    vec![[45, 8, 7]; 26]
                );
                Ok(())
            })
            .unwrap();
        let token = CancellationToken::new();
        token.request_cancel("test");
        let _ = token
            .with_scope(|scope| resize(&[[1]], [1, 1], [4096, 4096], &scope))
            .expect_err("cancel before allocation");
    }
}
