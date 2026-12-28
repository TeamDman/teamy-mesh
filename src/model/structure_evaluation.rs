use arbitrary::Arbitrary;
use facet::Facet;

/// Explicit synthetic structure controls. Worker jobs continue to use
/// separate branches and a CPU timestep embedding.
#[derive(Clone, Copy, Debug, Facet, PartialEq, Eq, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum StructureEvaluation {
    /// Build exponential frequencies, sine and cosine on the same device as the transformer.
    CudaClock,
    /// Also pair the negative and image branches in one guided evaluation.
    Paired,
    /// Also use one fused CUDA attention call for all query rows.
    FullAttention,
}

#[cfg(feature = "native-encoder")]
impl StructureEvaluation {
    pub(super) fn pairs_branches(self) -> bool {
        matches!(self, Self::Paired | Self::FullAttention)
    }
}
