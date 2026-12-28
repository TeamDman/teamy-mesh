use super::OperatorReport;
use super::SampleCheckpoint;
use crate::model::Schedule;
use crate::model::WeightReport;
use crate::sdk::GpuStageMemory;
use crate::sdk::Progress;
use facet::Facet;
use std::path::PathBuf;

/// One pass may intentionally stop before its last step. The next pass can
/// resume from the descriptor without re-running completed network evaluations.
#[derive(Clone, Debug, Facet, PartialEq)]
pub struct SampleReport {
    pub schedule: Schedule,
    pub weights: WeightReport,
    pub resumed_after: usize,
    pub complete: bool,
    pub checkpoint: SampleCheckpoint,
    pub descriptor: PathBuf,
    pub latent: PathBuf,
    pub progress: Progress,
    #[facet(default)]
    pub gpu_stage: Option<GpuStageMemory>,
    #[facet(default)]
    pub operators: Option<OperatorReport>,
}
