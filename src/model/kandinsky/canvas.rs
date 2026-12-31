use super::resampler::resize;
use crate::asset::SourceImage;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use half::f16;
use image::ExtendedColorType;
use image::ImageEncoder;
use image::codecs::png::PngEncoder;
use std::array;
use std::path::Path;
use teamy_cancellation::CancellationScope;

pub(super) const SIDE: usize = 1024;
const TARGET: f64 = 998.; // int(1024 * 0.975), before scaling the shorter side.

/// RGBA composited on white with the separate foreground alpha preserved.
#[derive(Debug)]
pub struct Canvas {
    pub(crate) rgba: Vec<[f32; 4]>,
    pub(crate) recentered: bool,
    pub(crate) foreground: [usize; 4],
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Normalized colors quantize to 0 through 255"
)]
fn quantize(value: f32) -> u8 {
    (value * 255.).round_ties_even().clamp(0., 255.) as u8
}

impl Canvas {
    /// Prepare the geometry canvas. Border contact disables recentering.
    ///
    /// # Errors
    /// A cancelled scope or a missing or degenerate subject prevents conditioning.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "A validated input is at most 4096 square. The longest recentered dimension is at most 998."
    )]
    pub fn prepare(image: &SourceImage, cancel: &CancellationScope) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let [w, h] = image.dimensions();
        let pixels = image.rgba.as_raw().as_chunks::<4>().0;
        let square = resize(pixels, [w as usize, h as usize], [SIDE; 2], false, cancel)?;
        let mut rgba = Vec::with_capacity(square.len());
        let [mut x0, mut y0, mut x1, mut y1] = [SIDE, SIDE, 0, 0];
        for (y, row) in square.as_chunks::<SIDE>().0.iter().enumerate() {
            cancel.bail_if_cancelled()?;
            for (x, p) in row.iter().enumerate() {
                if p[3] != 0 {
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                    y0 = y0.min(y);
                    y1 = y1.max(y);
                }
                let a = f32::from(p[3]) / 255.;
                let channel = |v| f32::from(v) / 255. * a + (1. - a);
                rgba.push([channel(p[0]), channel(p[1]), channel(p[2]), a]);
            }
        }
        ensure!(
            x0 < SIDE,
            "The image has no visible pixels at conditioning resolution"
        );
        ensure!(
            x1 > x0 + 4 && y1 > y0 + 4,
            "The subject must span at least six pixels in both axes on the conditioning canvas"
        );
        let recentered = x0 > 0 && y0 > 0 && x1 < SIDE - 1 && y1 < SIDE - 1;
        if recentered {
            let dx = x1 - x0;
            let dy = y1 - y0;
            let scale = TARGET / dx.max(dy) as f64;
            // Scale the span, then sample the inclusive crop.
            let width = ((dx as f64 * scale) as usize).max(1);
            let height = ((dy as f64 * scale) as usize).max(1);
            let mut crop = Vec::with_capacity((dx + 1) * (dy + 1));
            for row in rgba.as_chunks::<SIDE>().0.iter().skip(y0).take(dy + 1) {
                cancel.bail_if_cancelled()?;
                crop.extend(row[x0..=x1].iter().map(|p| p.map(quantize)));
            }
            let object = resize(&crop, [dx + 1, dy + 1], [width, height], true, cancel)?;
            let left = (SIDE - width) / 2;
            let top = (SIDE - height) / 2;
            rgba.fill([1., 1., 1., 0.]);
            for (y, row) in object.chunks_exact(width).enumerate() {
                cancel.bail_if_cancelled()?;
                let offset = (top + y) * SIDE + left;
                for (dst, src) in rgba[offset..offset + width].iter_mut().zip(row) {
                    *dst = src.map(|c| f32::from(c) / 255.);
                }
            }
        }
        Ok(Self {
            rgba,
            recentered,
            foreground: [x0, y0, x1, y1],
        })
    }

    /// Canvas float32 values in height, width, RGBA order.
    #[must_use]
    pub fn pixels(&self) -> &[[f32; 4]] {
        &self.rgba
    }

    /// The image processor outputs float16 before DINO resizes in float32.
    pub(super) fn half_pixels(&self, cancel: &CancellationScope) -> Result<Vec<[f16; 4]>> {
        let mut result = Vec::with_capacity(self.rgba.len());
        for row in self.rgba.as_chunks::<SIDE>().0 {
            cancel.bail_if_cancelled()?;
            result.extend(row.iter().map(|p| p.map(f16::from_f32)));
        }
        Ok(result)
    }

    /// # Errors
    /// Requires a new PNG filename. Existing files and cancelled writes are preserved.
    pub fn save_preview(&self, path: &Path, cancel: &CancellationScope) -> Result<()> {
        cancel.bail_if_cancelled()?;
        ensure!(
            path.extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("png")),
            "Choose a new .png destination"
        );
        let mut bytes = Vec::new();
        PngEncoder::new(&mut bytes).write_image(
            self.preview_rgb().as_flattened(),
            1024,
            1024,
            ExtendedColorType::Rgb8,
        )?;
        file_io::write_new(path, &bytes, cancel)?;
        Ok(())
    }

    /// Opaque RGB preview. Alpha has already been applied to white.
    #[must_use]
    pub fn preview_rgb(&self) -> Vec<[u8; 3]> {
        self.rgba
            .iter()
            .map(|p| array::from_fn(|i| quantize(p[i])))
            .collect()
    }
}
