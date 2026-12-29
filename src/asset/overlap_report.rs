use super::OverlapCounts;
use facet::Facet;

/// Optional interior-intersection pass. Edges, single vertices and
/// point contacts are deliberately outside the count.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct OverlapReport {
    pub geometry: OverlapCounts,
    pub uv: OverlapCounts,
}
