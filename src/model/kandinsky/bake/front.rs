//! Stable front propagation for a single observed mask and five channels.
//! The radius-three Navier-Stokes interpolation follows `OpenCV` 4.11.0.
//! See reference/kandinsky/NOTICES.md for the Intel license.
use super::Pixel;
use super::transport::interpolate;
use eyre::Result;
use eyre::ensure;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use teamy_cancellation::CancellationScope;

#[expect(
    clippy::cast_possible_truncation,
    reason = "Round each eikonal update back to f32 as in the pinned implementation"
)]
fn arrival(time: &[f32], p: usize, stride: usize) -> f32 {
    // The first-order upwind solution is monotone in both neighbors.
    let x = f64::from(time[p - 1].min(time[p + 1]));
    let y = f64::from(time[p - stride].min(time[p + stride]));
    let d = (x - y).abs();
    if d >= 1. {
        (x.min(y) + 1.) as f32
    } else {
        (0.5 * (x + y + (2. - d * d).sqrt())) as f32
    }
}

pub(super) struct Front<'a> {
    pub pixels: &'a mut [Pixel],
    pub width: usize,
    pub height: usize,
    pub time: Vec<f32>,
}
impl<'a> Front<'a> {
    pub fn new(pixels: &'a mut [Pixel], width: usize) -> Self {
        let height = pixels.len() / width;
        Self {
            pixels,
            width,
            height,
            time: vec![1e6; (width + 2) * (height + 2)],
        }
    }
    pub fn fill(&mut self, known: &[bool], cancel: &CancellationScope) -> Result<usize> {
        let stride = self.width + 2;
        let mut remaining = 0;
        for (r, row) in known.chunks_exact(self.width).enumerate() {
            cancel.bail_if_cancelled()?;
            for (c, &observed) in row.iter().enumerate() {
                if !observed {
                    self.time[(r + 1) * stride + c + 1] = f32::INFINITY;
                    remaining += 1;
                }
            }
        }
        let missing = remaining;
        let mut visits = 0_usize;
        let mut queue = BinaryHeap::new();
        let mut id = 0_u32;
        let adjacent = |p: usize| [p - stride, p - 1, p + stride, p + 1];
        for y in 1..=self.height {
            cancel.bail_if_cancelled()?;
            for x in 1..=self.width {
                let p = y * stride + x;
                if self.time[p].is_finite()
                    && adjacent(p).iter().any(|&k| self.time[k].is_infinite())
                {
                    self.time[p] = 0.;
                    queue.push(Reverse((0_u32, id, u32::try_from(p)?)));
                    id += 1;
                }
            }
        }
        while let Some(Reverse((_, _, pos))) = queue.pop() {
            visits += 1;
            if visits.is_multiple_of(512) {
                cancel.bail_if_cancelled()?;
            }
            for p in adjacent(pos as usize) {
                if self.time[p].is_finite() {
                    continue;
                }
                let distance = arrival(&self.time, p, stride);
                let y = p / stride - 1;
                let x = p % stride - 1;
                self.pixels[y * self.width + x] = interpolate(self, x, y);
                self.time[p] = distance;
                queue.push(Reverse((distance.to_bits(), id, u32::try_from(p)?)));
                id += 1;
                remaining -= 1;
            }
        }
        ensure!(remaining == 0, "Unseeded texture region");
        Ok(missing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_1_SQRT_2;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn order_and_cross_neighbors_use_rounded_distances() {
        let t = [
            0.,
            0.,
            0.,
            0.,
            f32::INFINITY,
            f32::INFINITY,
            0.,
            f32::INFINITY,
            0.,
        ];
        assert_eq!(arrival(&t, 4, 3).to_bits(), FRAC_1_SQRT_2.to_bits());
    }
    #[test]
    fn tiny_projection_retains_the_single_observation() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            for (n, w) in [(7, 1), (7, 7), (49, 7)] {
                let mut mask = vec![false; n];
                mask[n / 2] = true;
                let color = [13, 228, 120, 92, 7];
                let mut pixels = vec![[0; 5]; n];
                pixels[n / 2] = color;
                assert_eq!(Front::new(&mut pixels, w).fill(&mask, &scope)?, n - 1);
                assert!(pixels.iter().all(|&p| p == color));
            }
            Ok(())
        })
    }
}
