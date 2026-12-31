use facet::Facet;

/// Accepted signed-distance field additions. The original samples are immutable.
#[derive(Debug, Clone, Facet)]
pub struct RepairReport {
    pub candidates: usize,
    pub narrowed: usize,
    pub cells: usize,
    pub corners: usize,
    pub triangles: usize,
}
