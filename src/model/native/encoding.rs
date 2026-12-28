use super::TokenReport;
use crate::model::WeightReport;
use crate::sdk::GpuStageMemory;
use facet::Facet;

/// Receipts for one resident model and one or both image sizes.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct Encoding {
    pub weights: WeightReport,
    /// Present only for an explicitly selected, completed device pass.
    #[facet(default)]
    pub gpu_stage: Option<GpuStageMemory>,
    pub sequences: Vec<TokenReport>,
}
