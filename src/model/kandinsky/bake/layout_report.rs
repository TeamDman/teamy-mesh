use super::ChartReport;
use crate::model::kandinsky::TensorInfo;
use facet::Facet;

/// Native atlas with bottom-left UV origin, like the reference UV bundle.
#[derive(Debug, Facet)]
pub struct LayoutReport {
    pub points: TensorInfo,
    pub faces: TensorInfo,
    pub uv: TensorInfo,
    pub charts: ChartReport,
    pub elapsed_ms: u64,
}
