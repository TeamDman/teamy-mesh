use super::trace_condition_comparison::rounded;
use super::trace_metrics::Moments;
use super::trace_metrics::TraceMetrics;
use crate::file_io;
use crate::model::SampleCheckpoint;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Provenance for a texture comparison that uses a native shape. Include
/// both stored f32 values and the actual bfloat16 network inputs.
#[derive(Debug, Facet, PartialEq)]
pub struct ShapeInputComparison {
    pub checkpoint: SampleCheckpoint,
    pub reference_sha256: String,
    pub raw_f32: TraceMetrics,
    pub rounded_bf16: TraceMetrics,
}

impl ShapeInputComparison {
    pub(super) fn compare(
        checkpoint: SampleCheckpoint,
        reference: &[u8],
        native: &[u8],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            reference.len() == native.len()
                && native.len() == checkpoint.tokens * 128
                && file_io::digest(native, cancel)? == checkpoint.latent_sha256,
            "Shape conditioning does not match its checkpoint"
        );
        let raw_f32 = TraceMetrics::dense("shape-input-f32", reference, native, cancel)?;
        let mut narrowed = Moments::default();
        for (index, (&original, &local)) in reference
            .as_chunks::<4>()
            .0
            .iter()
            .zip(native.as_chunks::<4>().0)
            .enumerate()
        {
            if index % 4096 == 0 {
                cancel.bail_if_cancelled()?;
            }
            let left = rounded(f32::from_le_bytes(original))?;
            let right = rounded(f32::from_le_bytes(local))?;
            narrowed.sample(f64::from(left), f64::from(right), [index; 2]);
        }
        Ok(Self {
            checkpoint,
            reference_sha256: file_io::digest(reference, cancel)?,
            raw_f32,
            rounded_bf16: narrowed.finish("shape-input-bf16")?,
        })
    }
}
