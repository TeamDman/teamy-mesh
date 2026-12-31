use super::Canvas;
use super::Conditioning;
use super::ConditioningReport;
use super::Flow;
use super::InputReport;
use crate::asset::SourceImage;
use eyre::Result;
use sha2::Digest;
use sha2::Sha256;
use teamy_cancellation::CancellationScope;

/// Independent geometry inputs. Preparation never starts a worker or loads a model.
#[derive(Debug)]
pub struct Inputs {
    pub canvas: Canvas,
    pub coarse: Conditioning,
    pub detail: Conditioning,
    pub report: InputReport,
}

pub(super) fn hash_f32(values: &[f32], cancel: &CancellationScope) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut bytes = Vec::with_capacity(65536);
    for chunk in values.chunks(16384) {
        cancel.bail_if_cancelled()?;
        bytes.clear();
        bytes.extend(chunk.iter().copied().flat_map(f32::to_le_bytes));
        hasher.update(&bytes);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

impl Inputs {
    /// # Errors
    /// Invalid masks and cancellation abort before any model access.
    pub fn prepare(image: &SourceImage, cancel: &CancellationScope) -> Result<Self> {
        let canvas = Canvas::prepare(image, cancel)?;
        let pixels = canvas.half_pixels(cancel)?;
        let mut hasher = Sha256::new();
        let mut bytes = Vec::with_capacity(32768);
        for c in 0..4 {
            for chunk in pixels.chunks(16384) {
                cancel.bail_if_cancelled()?;
                bytes.clear();
                bytes.extend(chunk.iter().flat_map(|p| p[c].to_le_bytes()));
                hasher.update(&bytes);
            }
        }
        let coarse = Conditioning::prepare(&pixels, Flow::Coarse, cancel)?;
        let detail = Conditioning::prepare(&pixels, Flow::Detail, cancel)?;
        let report = InputReport {
            source_sha256: image.sha256().to_owned(),
            foreground: canvas.foreground,
            recentered: canvas.recentered,
            canvas_sha256: hash_f32(canvas.rgba.as_flattened(), cancel)?,
            half_sha256: format!("{:x}", hasher.finalize()),
            coarse: ConditioningReport::measure(&coarse, cancel)?,
            detail: ConditioningReport::measure(&detail, cancel)?,
        };
        Ok(Self {
            canvas,
            coarse,
            detail,
            report,
        })
    }
}
