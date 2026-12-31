use crate::model::kandinsky::Observation;
use crate::model::kandinsky::TexturePhase;
use crate::sdk::GpuStageMemory;
use facet::Facet;

#[derive(Debug, Facet)]
pub struct TextureReport {
    pub phase: TexturePhase,
    pub seed: u32,
    /// False for a raw external tensor bundle without a native seed receipt.
    pub seed_bound: bool,
    pub start_step: Option<u16>,
    pub completed_steps: Option<u16>,
    pub elapsed_ms: u64,
    pub gpu: GpuStageMemory,
    pub tensors: Vec<Observation>,
}
