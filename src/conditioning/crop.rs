//! The fixed TRELLIS.2 crop. Positive foreground alpha, no dilation, a black
//! background, pad factor 1, then a 1024-square composite and its 512 view.
use super::Preparation;
use super::Prepared;
use super::lanczos::resize;
use crate::asset::SourceImage;
use eyre::Result;
use eyre::ensure;
use image::RgbImage;
use sha2::Digest;
use sha2::Sha256;
use std::borrow::Cow;
use teamy_cancellation::CancellationScope;

fn reversed(pixels: &[[u8; 4]], size: [usize; 2], cancel: &CancellationScope) -> Result<bool> {
    let [w, h] = size;
    let mut rims = 0_u64;
    let mut center = 0_u64;
    for (y, row) in pixels.chunks_exact(w).enumerate() {
        cancel.bail_if_cancelled()?;
        rims += u64::from(row[0][3]) + u64::from(row[w - 1][3]);
        if y == 0 || y == h - 1 {
            rims += row.iter().map(|pixel| u64::from(pixel[3])).sum::<u64>();
        }
        if (h / 4..h - h / 4).contains(&y) {
            center += row[w / 4..w - w / 4]
                .iter()
                .map(|pixel| u64::from(pixel[3]))
                .sum::<u64>();
        }
    }
    let n = u64::try_from((w - 2 * (w / 4)) * (h - 2 * (h / 4)))?;
    Ok(rims > 255 * u64::try_from(w + h)? && center * 2 < n * 255)
}

fn alpha(byte: u8, invert: bool) -> f32 {
    let a = f32::from(byte) / 255.;
    let a = if invert { 1. - a } else { a };
    if a < 0.05 { 0. } else { a }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "The reference truncates the clamped normalized product to a byte before Lanczos filtering."
)]
fn byte(x: f32) -> u8 {
    (x.clamp(0., 1.) * 255.) as u8
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "The original size is validated as 2 through 4096. The reference truncates scaled dimensions."
)]
fn scene_size(size: [usize; 2]) -> Result<[usize; 2]> {
    let longest = size[0].max(size[1]);
    if longest <= 1024 {
        return Ok(size);
    }
    let scale = 1024. / longest as f64;
    let reduced = size.map(|n| (n as f64 * scale) as usize);
    ensure!(
        !reduced.contains(&0),
        "This aspect ratio collapses a side of the encoder input. Pad the image first"
    );
    Ok(reduced)
}

fn scene<'a>(
    pixels: &'a [[u8; 4]],
    size: [usize; 2],
    target: [usize; 2],
    reverse: bool,
    cancel: &CancellationScope,
) -> Result<Cow<'a, [[u8; 4]]>> {
    if size == target {
        return Ok(Cow::Borrowed(pixels));
    }
    let mut premask = Vec::with_capacity(pixels.len());
    for row in pixels.chunks_exact(size[0]) {
        cancel.bail_if_cancelled()?;
        premask.extend(
            row.iter()
                .map(|&[r, g, b, a]| [r, g, b, byte(alpha(a, reverse))]),
        );
    }
    // Independent channel filtering. The output mask can have small nonzero
    // samples below 0.05, so it must not be thresholded a second time.
    Ok(Cow::Owned(resize(&premask, size, target, cancel)?))
}

fn foreground(
    mask: &[f32],
    w: usize,
    opposite: bool,
    cancel: &CancellationScope,
) -> Result<Option<[i32; 4]>> {
    let mut lo = [i32::MAX; 2];
    let mut hi = [-1; 2];
    for (y, row) in mask.chunks_exact(w).enumerate() {
        cancel.bail_if_cancelled()?;
        for (x, &opacity) in row.iter().enumerate() {
            let v = byte(opacity);
            if (if opposite { 255 - v } else { v }) > 204 {
                for (axis, coord) in [i32::try_from(x)?, i32::try_from(y)?]
                    .into_iter()
                    .enumerate()
                {
                    lo[axis] = lo[axis].min(coord);
                    hi[axis] = hi[axis].max(coord);
                }
            }
        }
    }
    if hi[0] < 0 {
        return Ok(None);
    }
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]) + 1;
    let side = span + span % 2;
    // Endpoints are exclusive and the fractional origin is truncated toward zero.
    let x = (lo[0] + hi[0] - side) / 2;
    let y = (lo[1] + hi[1] - side) / 2;
    Ok(Some([x, y, x + side, y + side]))
}

fn composite(
    data: &[[u8; 4]],
    mask: &[f32],
    width: usize,
    rect: [i32; 4],
    cancel: &CancellationScope,
) -> Result<Vec<[u8; 3]>> {
    let [left, top, right, bottom] = rect;
    let mut pixels = Vec::with_capacity(usize::try_from((right - left) * (bottom - top))?);
    for y in top..bottom {
        cancel.bail_if_cancelled()?;
        for x in left..right {
            if let (Ok(x), Ok(y)) = (usize::try_from(x), usize::try_from(y))
                && x < width
                && y < data.len() / width
            {
                let i = y * width + x;
                let [red, green, blue, _] = data[i];
                pixels.push([red, green, blue].map(|c| byte(f32::from(c) / 255. * mask[i])));
            } else {
                pixels.push([0; 3]);
            }
        }
    }
    resize(
        &pixels,
        [
            usize::try_from(right - left)?,
            usize::try_from(bottom - top)?,
        ],
        [1024; 2],
        cancel,
    )
}

impl SourceImage {
    /// Black composite for the pinned conditioning pass.
    ///
    /// # Errors
    /// Fails on invalid scale or aspect ratio, allocation shape mismatch or cancellation.
    pub fn prepare(&self, resolution: u32, cancel: &CancellationScope) -> Result<Prepared> {
        ensure!(
            matches!(resolution, 512 | 1024),
            "Select the 512 or 1024 conditioning pass"
        );
        let original = self.dimensions();
        let size = [usize::try_from(original[0])?, usize::try_from(original[1])?];
        let data = self.rgba.as_raw().as_chunks::<4>().0;
        let inverted = reversed(data, size, cancel)?;
        let target = scene_size(size)?;
        let reduced = scene(data, size, target, inverted, cancel)?;
        let [w, h] = target;
        let mut mask = reduced
            .iter()
            .map(|p| {
                if size == target {
                    alpha(p[3], inverted)
                } else {
                    f32::from(p[3]) / 255.
                }
            })
            .collect::<Vec<_>>();
        let mut recovery = false;
        let rect = if let Some(bounds) = foreground(&mask, w, false, cancel)? {
            bounds
        } else if let Some(bounds) = foreground(&mask, w, true, cancel)? {
            recovery = true;
            for a in &mut mask {
                *a = 1. - *a;
            }
            bounds
        } else {
            [0, 0, i32::try_from(w)?, i32::try_from(h)?]
        };
        let high = composite(&reduced, &mask, w, rect, cancel)?;
        let values = if resolution == 1024 {
            high
        } else {
            resize(&high, [1024; 2], [512; 2], cancel)?
        };
        let pixels = RgbImage::from_raw(resolution, resolution, values.into_flattened())
            .ok_or_else(|| eyre::eyre!("Invalid encoder buffer"))?;
        cancel.bail_if_cancelled()?;
        let report = Preparation {
            source_sha256: self.digest.clone(),
            source_size: original,
            scene_size: [u32::try_from(w)?, u32::try_from(h)?],
            crop: rect,
            inverted,
            recovery,
            resolution,
            pixel_sha256: format!("{:x}", Sha256::digest(pixels.as_raw())),
            output: None,
        };
        Ok(Prepared { report, pixels })
    }
}
