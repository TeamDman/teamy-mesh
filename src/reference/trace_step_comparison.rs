use super::grid_overlap::GridOverlap;
use super::native_run::read_controlled;
use super::trace_comparison::capture;
use super::trace_metrics::TraceMetrics;
use crate::file_io;
use crate::model::SampleCheckpoint;
use crate::model::Stage;
use eyre::Result;
use eyre::bail;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Isolate one flow by requiring the exact same input features, sparse
/// coordinates, weights, step count, seed and shape conditioning.
#[derive(Debug, Facet, PartialEq)]
pub struct TraceStepComparison {
    pub reference_glb_sha256: String,
    pub checkpoint: SampleCheckpoint,
    pub values: TraceMetrics,
    pub padding: Option<TraceMetrics>,
}

impl TraceStepComparison {
    /// Compare the terminal checkpoint of one controlled native stage.
    ///
    /// # Errors
    /// Rejects corrupt or incomplete captures, different input digests,
    /// inconsistent checkpoints, nonfinite values and cancellation.
    pub fn measure(
        reference: &Path,
        descriptor: &Path,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let (reference_glb_sha256, data) = capture(reference, cancel)?;
        let header = file_io::read_limited(descriptor, 8192, cancel)?;
        let stage = facet_json::from_slice::<SampleCheckpoint>(&header)?.stage;
        let (features, mask, shape, target) = match stage {
            Stage::Structure => (0, None, None, 2),
            Stage::Shape512 => (0, Some(3), None, 4),
            Stage::Shape1024 => (1, Some(5), None, 6),
            Stage::Texture => (1, Some(5), Some(6), 7),
        };
        let (checkpoint, native) = read_controlled(
            descriptor,
            stage,
            data.bytes(features),
            mask.map(|i| data.bytes(i)),
            shape.map(|i| data.bytes(i)),
            cancel,
        )?;
        let control = data.bytes(target);
        let (values, padding) = if stage == Stage::Structure {
            let active = 8 * 4096 * 4;
            (
                TraceMetrics::dense(
                    "structure-active",
                    &control[..active],
                    &native[..active],
                    cancel,
                )?,
                Some(TraceMetrics::dense(
                    "structure-padding",
                    &control[active..],
                    &native[active..],
                    cancel,
                )?),
            )
        } else {
            (
                TraceMetrics::dense(
                    &format!("{stage:?}").to_ascii_lowercase(),
                    control,
                    &native,
                    cancel,
                )?,
                None,
            )
        };
        Ok(Self {
            reference_glb_sha256,
            checkpoint,
            values,
            padding,
        })
    }

    /// Compare a binary occupancy mask with the isolated capture at that side.
    ///
    /// # Errors
    /// Rejects malformed or disjoint masks, invalid captures and cancellation.
    pub fn grid(reference: &Path, mask: &Path, cancel: &CancellationScope) -> Result<GridOverlap> {
        let (_, data) = capture(reference, cancel)?;
        let grid = file_io::read_limited(mask, 64 * 64 * 64, cancel)?;
        let (side, index) = match grid.len() {
            32_768 => (32, 3),
            262_144 => (64, 5),
            _ => {
                bail!("Expected a 32 or 64 occupancy grid");
            }
        };
        Ok(GridOverlap::align(side, data.bytes(index), &grid, cancel)?.0)
    }
}
