use facet::Facet;

#[derive(Debug, Clone, Facet, PartialEq, Eq, Default)]
pub struct CleanupReport {
    pub isolated_triangles: usize,
    pub degenerate_triangles: usize,
    pub duplicate_triangles: usize,
    pub unused_vertices: usize,
    /// Two opposite hemispheres per sample. Each ray gets one reflection.
    pub ray_pairs: u64,
    pub positive: u64,
    pub negative: u64,
    pub patches: usize,
    pub reversed_patches: usize,
    pub reversed_faces: usize,
}
