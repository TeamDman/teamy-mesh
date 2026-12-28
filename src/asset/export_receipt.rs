use super::Asset;
use super::ExportPart;
use crate::file_io;
use eyre::Result;
use facet::Facet;
use std::io::Cursor;
use std::path::Path;
use std::path::PathBuf;
use teamy_cancellation::CancellationScope;
#[derive(Clone, Debug, Facet)]
pub struct ExportReceipt {
    pub path: PathBuf,
    pub bytes: usize,
    pub sha256: String,
    pub part: ExportPart,
    pub review: Vec<String>,
}

impl ExportReceipt {
    /// Audit the bytes once and publish that exact GLB or an extracted map.
    ///
    /// # Errors
    /// Propagates read, inspection, encoding, cancellation and no-overwrite failures.
    pub fn export(
        input: &Path,
        output: &Path,
        part: ExportPart,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        Self::verified(input, output, part, None, cancel)
    }
    pub(crate) fn verified(
        input: &Path,
        output: &Path,
        part: ExportPart,
        expected: Option<&str>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let bytes = file_io::read(input, cancel)?;
        if let Some(hash) = expected {
            eyre::ensure!(
                file_io::digest(&bytes, cancel)? == hash,
                "Retained model digest changed"
            );
        }
        let asset = Asset::decode(&bytes, cancel)?;
        let inspection = asset.inspect(cancel)?;
        let data = match part {
            ExportPart::Model => bytes,
            ExportPart::BaseColor | ExportPart::MetallicRoughness => {
                let img = if part == ExportPart::BaseColor {
                    &asset.base
                } else {
                    &asset.surface
                };
                let mut buffer = Cursor::new(Vec::new());
                img.write_to(&mut buffer, image::ImageFormat::Png)?;
                buffer.into_inner()
            }
        };
        let sha256 = file_io::digest(&data, cancel)?;
        let path = file_io::write_new(output, &data, cancel)?;
        Ok(Self {
            path,
            bytes: data.len(),
            sha256,
            part,
            review: inspection.review,
        })
    }
}
