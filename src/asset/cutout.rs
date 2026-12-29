use super::ColorKey;
use super::CutoutReport;
use super::SourceImage;
use super::encode_png;
use super::png;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use image::RgbaImage;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Local color-key preview. Images stay in memory until the caller
/// explicitly chooses an output file.
#[derive(Debug)]
pub struct Cutout {
    pub(crate) original: RgbaImage,
    pub(crate) result: RgbaImage,
    pub(crate) report: CutoutReport,
}

impl Cutout {
    /// Compute edge-connected transparency on a bounded static PNG.
    /// # Errors
    /// Rejects invalid images or settings and propagates cancellation.
    pub fn open(path: &Path, settings: ColorKey, cancel: &CancellationScope) -> Result<Self> {
        settings.validate()?;
        let bytes = file_io::read_limited(path, 256 * 1024 * 1024, cancel)?;
        let source_sha256 = file_io::digest(&bytes, cancel)?;
        let original = png(&bytes)?.into_rgba8();
        drop(bytes);
        let (w, h) = original.dimensions();
        ensure!(w >= 2 && h >= 2, "Use a PNG at least 2 pixels per side");
        let (x, y) = settings.corner.point(w, h);
        let [red, green, blue, alpha] = original.get_pixel(x, y).0;
        ensure!(
            alpha >= 230,
            "Choose an opaque background corner or open the transparent PNG directly"
        );
        let mut report = CutoutReport {
            dimensions: [w, h],
            source_sha256,
            settings,
            background: [red, green, blue],
            removed_pixels: 0,
            softened_pixels: 0,
            usable: false,
            output: None,
            output_sha256: None,
            output_bytes: None,
        };
        let mut result = original.clone();
        key_edges(&mut result, &mut report, cancel)?;
        Ok(Self {
            original,
            result,
            report,
        })
    }

    #[must_use]
    pub const fn report(&self) -> &CutoutReport {
        &self.report
    }

    #[must_use]
    pub const fn image(&self) -> &RgbaImage {
        &self.result
    }

    #[must_use]
    pub const fn original(&self) -> &RgbaImage {
        &self.original
    }

    /// Write a new, independently validated RGBA PNG.
    /// # Errors
    /// Rejects an empty subject, invalid path, existing destination or cancellation.
    pub fn save(mut self, path: &Path, cancel: &CancellationScope) -> Result<CutoutReport> {
        cancel.bail_if_cancelled()?;
        ensure!(
            self.report.usable,
            "The cutout needs a visible subject. Try another corner or lower the tolerance"
        );
        ensure!(
            path.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png")),
            "Choose a new .png file"
        );
        ensure!(!path.try_exists()?, "Cutout destination already exists");
        drop(self.original);
        let bytes = encode_png(&self.result)?;
        drop(self.result);
        let source = SourceImage::decode(bytes, cancel)?;
        self.report.output_bytes = Some(source.bytes.len());
        self.report.output_sha256 = Some(source.digest);
        self.report.output = Some(file_io::write_new(path, &source.bytes, cancel)?);
        Ok(self.report)
    }
}

fn key_edges(
    image: &mut RgbaImage,
    report: &mut CutoutReport,
    cancel: &CancellationScope,
) -> Result<()> {
    cancel.bail_if_cancelled()?;
    let (width, height) = image.dimensions();
    let count = width * height;
    let mut seen = vec![false; count as usize];
    let mut frontier = Vec::new();
    let push = |at: u32, seen: &mut [bool], pending: &mut Vec<u32>| {
        if !seen[at as usize] {
            seen[at as usize] = true;
            pending.push(at);
        }
    };
    for x in 0..width {
        push(x, &mut seen, &mut frontier);
        push(count - width + x, &mut seen, &mut frontier);
    }
    for y in 1..height - 1 {
        push(y * width, &mut seen, &mut frontier);
        push((y + 1) * width - 1, &mut seen, &mut frontier);
    }

    let mut visited = 0_usize;
    while let Some(i) = frontier.pop() {
        if visited.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        visited += 1;
        let x = i % width;
        let y = i / width;
        let pixel = image.get_pixel_mut(x, y);
        let opacity = report.settings.opacity(report.background, pixel.0);
        if opacity == 255 {
            continue;
        }
        let before = pixel[3];
        pixel.0 = ColorKey::separate(pixel.0, report.background, opacity);
        if pixel[3] != before {
            if pixel[3] == 0 {
                report.removed_pixels += 1;
            } else {
                report.softened_pixels += 1;
            }
        }
        if x > 0 {
            push(i - 1, &mut seen, &mut frontier);
        }
        if x + 1 < width {
            push(i + 1, &mut seen, &mut frontier);
        }
        if y > 0 {
            push(i - width, &mut seen, &mut frontier);
        }
        if y + 1 < height {
            push(i + width, &mut seen, &mut frontier);
        }
    }
    cancel.bail_if_cancelled()?;
    for row in image.rows() {
        cancel.bail_if_cancelled()?;
        if row.into_iter().any(|p| p[3] >= 230) {
            report.usable = true;
            break;
        }
    }
    Ok(())
}
