use super::FlowCheckpoint;
use super::Observation;
use crate::sdk::GpuStageMemory;
use facet::Facet;

#[derive(Debug, Clone, Facet)]
pub struct FlowReport {
    pub checkpoint: FlowCheckpoint,
    pub completed: bool,
    pub elapsed_ms: u64,
    pub gpu: GpuStageMemory,
    pub tensors: Vec<Observation>,
}
