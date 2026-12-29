use super::MapError;
use crate::asset::Inspection;
use crate::sdk::Progress;
use facet::Facet;
use std::path::PathBuf;

/// Read-back audit of the new file and map differences from the target.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct BakeReport {
    pub volume_sampling: bool,
    pub source_triangles: usize,
    pub target_sha256: String,
    pub covered: MapError,
    pub filled: MapError,
    pub output: PathBuf,
    pub sha256: String,
    pub inspection: Inspection,
    pub progress: Progress,
}
