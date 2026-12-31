use super::RepairReport;
use super::TensorInfo;
use facet::Facet;

/// Marching cubes before mesh repair and decimation. A nonzero exposed
/// face count identifies a sign change at the sparse support boundary.
#[derive(Debug, Clone, Facet)]
pub struct SurfaceReport {
    pub crossings: i64,
    pub exposed: i64,
    pub repair: Option<RepairReport>,
    pub vertices: TensorInfo,
    pub faces: TensorInfo,
}
