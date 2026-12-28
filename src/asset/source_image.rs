use super::png;
use crate::file_io as io;
use eyre::Result;
use eyre::ensure;
use image::RgbaImage;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Verified single transparent PNG. The original bytes go to the isolated reference.
#[derive(Debug)]
pub struct SourceImage {
    pub(crate) rgba: RgbaImage,
    pub(crate) bytes: Vec<u8>,
    pub(crate) digest: String,
}

impl SourceImage {
    /// # Errors
    /// Rejects malformed or animated PNG, unsupported dimensions, empty and opaque masks.
    pub fn open(path: &Path, cancel: &CancellationScope) -> Result<Self> {
        let bytes = io::read_limited(path, 256 * 1024 * 1024, cancel)?;
        Self::decode(bytes, cancel)
    }

    pub(crate) fn decode(bytes: Vec<u8>, cancel: &CancellationScope) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let image = png(&bytes)?;
        ensure!(
            image.width() >= 2 && image.height() >= 2 && image.color().has_alpha(),
            "Use an RGBA PNG with a transparent background, 2 to 4096 pixels per side"
        );
        let rgba = image.into_rgba8();
        let mut low = 255;
        let mut high = 0;
        for row in rgba.rows() {
            cancel.bail_if_cancelled()?;
            for pixel in row {
                low = low.min(pixel[3]);
                high = high.max(pixel[3]);
            }
        }
        ensure!(
            low <= 12 && high >= 230,
            "The PNG needs a visible subject on a transparent background"
        );
        let digest = io::digest(&bytes, cancel)?;
        Ok(Self {
            rgba,
            bytes,
            digest,
        })
    }

    #[must_use]
    pub fn dimensions(&self) -> [u32; 2] {
        [self.rgba.width(), self.rgba.height()]
    }
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.digest
    }
}
