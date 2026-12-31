use super::Observation;
use crate::sdk::GpuStageMemory;
use facet::Facet;

#[derive(Debug, Clone, Facet)]
pub struct AnchorReport {
    pub seed: u32,
    pub occupied: i64,
    pub preview: Option<String>,
    pub elapsed_ms: u64,
    pub gpu: GpuStageMemory,
    pub tensors: Vec<Observation>,
}
