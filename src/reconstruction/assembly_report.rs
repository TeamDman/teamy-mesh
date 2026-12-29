use super::ExportTiming;
use super::PostprocessReport;
use crate::asset::Inspection;
use crate::sdk::Progress;
use facet::Facet;
use std::path::PathBuf;

/// The reduction target is a request. Inspection reports the actual triangle count.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct AssemblyReport {
    /// A previous request supplied a complete, matching CPU projection index.
    #[facet(default)]
    pub reused_index: bool,
    /// A complete prior export supplied this exact surface before UV packing.
    #[facet(default)]
    pub reused_surface: bool,
    /// True when the five PBR terms came from the sparse texture grid.
    pub volume_sampling: bool,
    pub source_triangles: usize,
    pub extracted_triangles: usize,
    #[facet(default)]
    pub postprocess: PostprocessReport,
    pub requested_triangles: Option<u32>,
    pub charts: usize,
    pub remesh: Option<u32>,
    pub output: PathBuf,
    pub sha256: String,
    pub inspection: Inspection,
    pub progress: Progress,
    /// Subphases of this export, included in the total elapsed time.
    #[facet(default)]
    pub export_timing: ExportTiming,
}
