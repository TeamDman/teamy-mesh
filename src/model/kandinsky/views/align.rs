#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "Validated coordinates are at most 4096, fit dimensions at most 512"
)]
use super::SIDE;
use super::lanczos;
use crate::asset::SourceImage;
use eyre::Result;
use eyre::eyre;
use image::RgbaImage;
use teamy_cancellation::CancellationScope;

fn bounds(width: usize, rows: impl Iterator<Item = bool>) -> Option<[usize; 4]> {
    let [mut x0, mut y0, mut x1, mut y1] = [usize::MAX, usize::MAX, 0, 0];
    for (i, hit) in rows.enumerate() {
        if hit {
            let x = i % width;
            let y = i / width;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    (x0 != usize::MAX).then(|| [x0, y0, x1 - x0, y1 - y0])
}

pub(super) fn align(
    image: &SourceImage,
    depth: &[f32],
    cancel: &CancellationScope,
) -> Result<RgbaImage> {
    cancel.bail_if_cancelled()?;
    let stride = image.rgba.width() as usize;
    let pixels = image.rgba.as_raw().as_chunks::<4>().0;
    let input = bounds(stride, pixels.iter().map(|p| p[3] > 0))
        .ok_or_else(|| eyre!("Transparent image"))?;
    let width = input[2] as f64;
    let height = input[3] as f64;
    let target_ratio = width / height;
    let mut nearest = None;
    let mut distance = f64::INFINITY;
    for view in depth.as_chunks::<{ SIDE * SIDE }>().0 {
        cancel.bail_if_cancelled()?;
        if let Some([_, _, w, h]) = bounds(SIDE, view.iter().map(|d| d * 255. >= 1.)) {
            let delta = (w as f64 / h as f64 - target_ratio).abs();
            if delta < distance {
                nearest = Some([w, h]);
                distance = delta;
            }
        }
    }
    let [w, h] = nearest.ok_or_else(|| eyre!("No visible depth samples"))?;
    // Use the inclusive depth endpoint but the full alpha crop. The
    // greater change in scale controls the reference image framing.
    let fit_x = (w - 1) as f64 * 1.1 / width;
    let fit_y = (h - 1) as f64 * 1.1 / height;
    let scale = if (1. - fit_x).abs() > (1. - fit_y).abs() {
        fit_x
    } else {
        fit_y
    };
    let fit = scale.min(SIDE as f64 / width).min(SIDE as f64 / height);
    let size = |s: f64| ((s * fit) as usize).clamp(1, SIDE);
    let [w, h] = [size(width), size(height)];
    let resized = lanczos::resize(pixels, stride, input, [w, h], cancel)?;
    let mut centered = vec![[0; 4]; SIDE * SIDE];
    for (j, line) in resized.chunks_exact(w).enumerate() {
        let start = ((SIDE - h) / 2 + j) * SIDE + (SIDE - w) / 2;
        centered[start..start + w].copy_from_slice(line);
    }
    RgbaImage::from_raw(SIDE as u32, SIDE as u32, centered.into_flattened())
        .ok_or_else(|| eyre!("Invalid RGBA canvas"))
}
