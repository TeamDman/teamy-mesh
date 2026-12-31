use super::CleanupReport;
use super::HoleReport;
use super::ReductionDigest;
use super::TensorInfo;
use crate::sdk::GpuStageMemory;
use facet::Facet;

#[derive(Debug, Clone, Facet)]
pub struct FinishReport {
    pub source_triangles: i64,
    pub requested_triangles: u32,
    pub rounds: u32,
    #[facet(default)]
    pub holes: HoleReport,
    pub cleanup: CleanupReport,
    #[facet(default)]
    pub trace: Vec<ReductionDigest>,
    pub vertices: TensorInfo,
    pub faces: TensorInfo,
    pub glb_sha256: String,
    pub elapsed_ms: u64,
    pub gpu: GpuStageMemory,
}
