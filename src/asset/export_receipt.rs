use super::Asset;
use super::ExportPart;
use crate::file_io;
use crate::reconstruction::indexed;
use eyre::Result;
use facet::Facet;
use image::ExtendedColorType;
use image::ImageEncoder;
use image::codecs::png::PngEncoder;
use std::path::Path;
use std::path::PathBuf;
use teamy_cancellation::CancellableWriter;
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
    /// Audit and publish the original model, an indexed native copy or a map.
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
            ExportPart::Indexed => indexed(asset, &bytes, &inspection, cancel)?,
            ExportPart::BaseColor | ExportPart::MetallicRoughness => {
                eyre::ensure!(
                    asset.has_material(),
                    "This geometry has no embedded material maps"
                );
                let img = if part == ExportPart::BaseColor {
                    &asset.base
                } else {
                    &asset.surface
                };
                let mut buffer = Vec::new();
                PngEncoder::new(CancellableWriter::new(&mut buffer, cancel)).write_image(
                    img.as_raw(),
                    img.width(),
                    img.height(),
                    ExtendedColorType::Rgb8,
                )?;
                buffer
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
