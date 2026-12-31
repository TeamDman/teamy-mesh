use super::Observation;
use crate::model::kandinsky::InputReport;
use crate::sdk::GpuStageMemory;
use facet::Facet;

#[derive(Debug, Clone, Facet)]
pub struct EncodeReport {
    pub inputs: InputReport,
    pub precision: String,
    /// First block backend at 1024 and 768 respectively.
    pub attention: Vec<String>,
    pub elapsed_ms: u64,
    pub tensors: Vec<Observation>,
    pub gpu: Option<GpuStageMemory>,
}
