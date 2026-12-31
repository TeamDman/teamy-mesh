//! Color transport along an advancing front, evaluated per channel.
//! The boundary differences and direction weights follow `OpenCV` 4.11.0.
//! See reference/kandinsky/NOTICES.md for the Intel license.
use super::Pixel;
use super::front::Front;
use std::array::from_fn;

fn difference(before: Option<u8>, center: u8, after: Option<u8>) -> f32 {
    let a = before.map(|v| f32::from(center.abs_diff(v)));
    let b = after.map(|v| f32::from(center.abs_diff(v)));
    match (a, b) {
        (Some(x), Some(y)) => x + y,
        (Some(x), None) | (None, Some(x)) => x * 2.,
        _ => 0.,
    }
}

impl Front<'_> {
    fn gradient(&self, x: usize, y: usize) -> [[f32; 2]; 5] {
        let w = self.width;
        let stride = w + 2;
        let t = (y + 1) * stride + x + 1;
        let valid = |i: usize| self.time[i].is_finite();
        let left = x.max(1).min(w - 1);
        let upper = y.max(1).min(self.height - 1);
        let right = x.min(w.saturating_sub(2));
        let lower = y.min(self.height.saturating_sub(2));
        let below = self.pixels[(lower + 1).min(self.height - 1) * w + left];
        let above = self.pixels[upper.saturating_sub(1) * w + left];
        let middle = self.pixels[lower * w + left];
        let prev = self.pixels[upper * w + left.saturating_sub(1)];
        let next = self.pixels[upper * w + (right + 1).min(w - 1)];
        let center = self.pixels[upper * w + left];
        from_fn(|channel| {
            let dy = difference(
                valid(t - stride).then_some(above[channel]),
                middle[channel],
                valid(t + stride).then_some(below[channel]),
            );
            let dx = difference(
                valid(t - 1).then_some(prev[channel]),
                center[channel],
                valid(t + 1).then_some(next[channel]),
            );
            [-dy, dx]
        })
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "Integer offsets are at most three texels, weights are f32, bytes are rounded with saturation"
)]
pub(super) fn interpolate(front: &Front<'_>, x: usize, y: usize) -> Pixel {
    let mut sums = [0f32; 5];
    let mut totals = [1e-20f32; 5];
    for row in y.saturating_sub(3)..=(y + 3).min(front.height - 1) {
        for col in x.saturating_sub(3)..=(x + 3).min(front.width - 1) {
            if front.time[(row + 1) * (front.width + 2) + col + 1].is_infinite() {
                continue;
            }
            let delta_x = col as f32 - x as f32;
            let delta_y = row as f32 - y as f32;
            let dist2 = delta_x * delta_x + delta_y * delta_y;
            if dist2 > 9. {
                continue;
            }
            let kernel = 1. / (dist2 * dist2 + 1.);
            let value = front.pixels[row * front.width + col];
            for (i, [gx, gy]) in front.gradient(col, row).into_iter().enumerate() {
                let dot = (delta_x * gx + delta_y * gy).abs();
                let direction = if dot <= 0.01 {
                    1e-6
                } else {
                    (f64::from(dot) / f64::from(dist2 * (gx * gx + gy * gy)).sqrt()) as f32
                };
                let weight = kernel * direction;
                sums[i] += weight * f32::from(value[i]);
                totals[i] += weight;
            }
        }
    }
    from_fn(|i| {
        (f64::from(sums[i]) / f64::from(totals[i]))
            .round_ties_even()
            .clamp(0., 255.) as u8
    })
}
