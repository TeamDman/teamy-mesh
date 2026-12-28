use super::Comparison;
use crate::model::Precision;
use crate::model::WeightReport;
use crate::sdk::GpuStageMemory;
use crate::sdk::Progress;
use facet::Facet;
use std::path::PathBuf;

/// The logit grid is always 64³. Pooling to 32³ operates on the positive occupancy mask.
#[derive(Clone, Debug, Facet, PartialEq)]
pub struct StructureReport {
    pub weights: WeightReport,
    /// Present only for an explicitly selected, completed device pass.
    #[facet(default)]
    pub gpu_stage: Option<GpuStageMemory>,
    pub precision: Precision,
    pub latent_sha256: String,
    pub logits_sha256: String,
    pub occupancy_sha256: String,
    pub side: u32,
    pub occupied: u32,
    pub cells: u32,
    pub progress: Progress,
    pub logits_path: Option<PathBuf>,
    pub occupancy_path: Option<PathBuf>,
    pub comparison: Option<Comparison>,
    pub differing_cells: Option<usize>,
}
