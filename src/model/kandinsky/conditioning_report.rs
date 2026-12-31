use super::Conditioning;
use super::inputs::hash_f32;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Image-only quantities. No encoder embedding is implied by a token count.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct ConditioningReport {
    pub size: u16,
    pub tokens: usize,
    pub luma_sha256: String,
    pub positions_sha256: String,
}
impl ConditioningReport {
    pub(super) fn measure(input: &Conditioning, cancel: &CancellationScope) -> Result<Self> {
        Ok(Self {
            size: input.size,
            tokens: input.positions.len(),
            luma_sha256: hash_f32(&input.luma, cancel)?,
            positions_sha256: hash_f32(input.positions.as_flattened(), cancel)?,
        })
    }
}
