use facet::Facet;

/// Directed boundary repair performed before simplifying the implicit surface.
#[derive(Debug, Default, Clone, Facet, Eq, PartialEq)]
pub struct HoleReport {
    pub boundary_edges: usize,
    pub cycles: usize,
    pub projected: usize,
    pub balanced: usize,
    pub fans: usize,
    pub added_triangles: usize,
    pub unresolved_edges: usize,
}
