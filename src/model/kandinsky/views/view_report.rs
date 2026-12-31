use super::SIDE;
use super::SixViews;
use crate::asset::png;
use crate::file_io;
use crate::model::Comparison;
use crate::model::kandinsky::Observation;
use crate::model::kandinsky::TensorInfo;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use image::ExtendedColorType;
use image::ImageEncoder;
use image::codecs::png::PngEncoder;
use std::fs;
use std::path::Path;
use teamy_cancellation::CancellationScope;

#[derive(Debug, Facet)]
pub struct ViewReport {
    pub visible: Vec<usize>,
    pub tensors: Vec<Observation>,
    pub aligned_rgba_sha256: String,
    pub aligned_different_bytes: Option<usize>,
    pub silhouette_different_pixels: Option<usize>,
}

fn bytes(values: &[f32], cancel: &CancellationScope) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for chunk in values.chunks(65_536) {
        cancel.bail_if_cancelled()?;
        ensure!(
            chunk.iter().all(|v| v.is_finite()),
            "Invalid conditioning value"
        );
        raw.extend(chunk.iter().flat_map(|v| v.to_le_bytes()));
    }
    Ok(raw)
}

fn reference_bytes(
    dir: &Path,
    name: &str,
    tensor: &TensorInfo,
    len: usize,
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    let path = dir.join(format!("{name}.json"));
    let header: TensorInfo = facet_json::from_slice(&file_io::read_limited(&path, 4096, cancel)?)?;
    ensure!(
        header.shape == tensor.shape && header.dtype == tensor.dtype,
        "Unexpected reference layout for {name}"
    );
    let reference = file_io::read_limited(&dir.join(format!("{name}.bin")), len, cancel)?;
    ensure!(
        reference.len() == len && file_io::digest(&reference, cancel)? == header.sha256,
        "Reference digest mismatch for {name}"
    );
    Ok(reference)
}

impl SixViews {
    fn record_views(
        &self,
        dir: &Path,
        compare: Option<&Path>,
        cancel: &CancellationScope,
    ) -> Result<ViewReport> {
        let mut silhouette_different_pixels = None;
        let mut tensors = Vec::new();
        for (name, shape, values) in [
            ("normal", vec![6, 512, 512, 3], self.normal.as_flattened()),
            (
                "position",
                vec![6, 512, 512, 3],
                self.position.as_flattened(),
            ),
            ("depth", vec![6, 512, 512], self.depth.as_slice()),
            ("cosine", vec![6, 512, 512], self.cosine.as_slice()),
            ("world_to_camera", vec![6, 3, 4], self.matrix.as_flattened()),
        ] {
            let raw = bytes(values, cancel)?;
            let tensor = TensorInfo {
                dtype: "torch.float32".into(),
                shape,
                sha256: file_io::digest(&raw, cancel)?,
            };
            let comparison = if let Some(source) = compare {
                let reference = reference_bytes(source, name, &tensor, raw.len(), cancel)?;
                if name == "depth" {
                    let reference = reference
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|v| f32::from_le_bytes(*v));
                    silhouette_different_pixels = Some(
                        values
                            .iter()
                            .copied()
                            .zip(reference)
                            .filter(|&(a, b)| (a > 0.) != (b > 0.))
                            .count(),
                    );
                }
                Some(Comparison::measure(&raw, &reference, cancel)?)
            } else {
                None
            };
            file_io::write_new(&dir.join(format!("{name}.bin")), &raw, cancel)?;
            file_io::write_new(
                &dir.join(format!("{name}.json")),
                facet_json::to_string(&tensor)?.as_bytes(),
                cancel,
            )?;
            tensors.push(Observation {
                name: name.into(),
                tensor,
                comparison,
            });
        }
        let aligned_different_bytes = if let Some(source) = compare {
            let data = file_io::read_limited(&source.join("aligned.png"), 4 * 1024 * 1024, cancel)?;
            let other = png(&data)?.into_rgba8();
            ensure!(
                other.dimensions() == self.aligned.dimensions(),
                "Invalid reference canvas"
            );
            Some(
                other
                    .iter()
                    .zip(self.aligned.iter())
                    .filter(|(a, b)| a != b)
                    .count(),
            )
        } else {
            None
        };
        let mut png_bytes = Vec::new();
        PngEncoder::new(&mut png_bytes).write_image(
            self.aligned.as_raw(),
            512,
            512,
            ExtendedColorType::Rgba8,
        )?;
        file_io::write_new(&dir.join("aligned.png"), &png_bytes, cancel)?;
        Ok(ViewReport {
            visible: self
                .depth
                .as_chunks::<{ SIDE * SIDE }>()
                .0
                .iter()
                .map(|d| d.iter().filter(|&&v| v > 0.).count())
                .collect(),
            aligned_rgba_sha256: file_io::digest(self.aligned.as_raw(), cancel)?,
            aligned_different_bytes,
            silhouette_different_pixels,
            tensors,
        })
    }
    /// Save a new set of conditions and optionally compare every scalar with
    /// a precomputed reference. A missing report marks an incomplete output.
    ///
    /// # Errors
    /// Returns cancellation, output or reference validation failures.
    pub fn save(
        &self,
        dir: &Path,
        compare: Option<&Path>,
        cancel: &CancellationScope,
    ) -> Result<ViewReport> {
        cancel.bail_if_cancelled()?;
        fs::create_dir(dir)?;
        let report = self.record_views(dir, compare, cancel)?;
        file_io::write_new(
            &dir.join("views.json"),
            facet_json::to_string(&report)?.as_bytes(),
            cancel,
        )?;
        Ok(report)
    }
}
