use super::Precision;
use super::Stage;
use super::StructureEvaluation;
use crate::sdk::Variant;
use facet::Facet;

/// The metadata is written last. An interrupted tensor transfer is never a checkpoint.
/// Each descriptor refers only to the adjacent .f32 file with the same stem.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct SampleCheckpoint {
    pub format: u32,
    pub stage: Stage,
    pub variant: Variant,
    pub seed: u32,
    pub precision: Precision,
    /// A CUDA checkpoint must never be resumed on the CPU, or vice versa.
    #[facet(default)]
    pub cuda: bool,
    /// Format 3 keeps diagnostic arithmetic separate from worker recovery.
    #[facet(default,skip_serializing_if = Option::is_none)]
    pub evaluation: Option<StructureEvaluation>,
    pub conditioning_sha256: String,
    pub occupancy_sha256: Option<String>,
    pub shape_sha256: Option<String>,
    pub weights_sha256: String,
    pub tokens: usize,
    pub completed: usize,
    pub latent_sha256: String,
}
