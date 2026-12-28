use crate::model::Precision;
use crate::model::Stage;
use crate::sdk::Variant;
use facet::Facet;
use std::path::PathBuf;

/// One native single-image flow pass. Conditioning and shape inputs are raw
/// contiguous little-endian float32. Coordinates come from a binary occupancy grid.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct SampleRequest {
    pub stage: Stage,
    pub variant: Variant,
    pub seed: u32,
    pub precision: Precision,
    pub conditioning: PathBuf,
    pub occupancy: Option<PathBuf>,
    pub shape: Option<PathBuf>,
    pub output: PathBuf,
    pub until: Option<usize>,
    pub resume: Option<PathBuf>,
}
