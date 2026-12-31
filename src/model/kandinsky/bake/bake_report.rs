use super::BakeComparison;
use super::CameraReport;
use super::FillReport;
use facet::Facet;

#[derive(Debug, Facet)]
pub struct BakeReport {
    pub elapsed_ms: u64,
    pub vertices: usize,
    pub triangles: usize,
    pub degenerate_uv: usize,
    pub covered_texels: usize,
    pub observed_texels: usize,
    pub conflicts: usize,
    pub owner_regions: usize,
    pub cameras: Vec<CameraReport>,
    pub fill: FillReport,
    pub comparison: Option<BakeComparison>,
    pub bytes: usize,
    pub sha256: String,
}
