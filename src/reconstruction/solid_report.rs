use facet::Facet;

/// Cell counts for the optional graph-cut surface. The shell cells
/// and fixed exterior are disjoint. Only free cells enter the cut.
#[derive(Debug, Clone, Copy, Facet, PartialEq, Eq)]
pub struct SolidReport {
    pub shell_points: usize,
    pub sites: usize,
    pub tetrahedra: usize,
    pub shell_cells: usize,
    pub exterior_cells: usize,
    pub free_cells: usize,
    pub solid_cells: usize,
    pub boundary_triangles: usize,
}
