use super::Observation;
use super::SurfaceReport;
use crate::model::kandinsky::Flow;
use crate::sdk::GpuStageMemory;
use facet::Facet;

#[derive(Debug, Clone, Facet)]
pub struct DecoderReport {
    pub stage: Flow,
    pub side: i64,
    pub active: i64,
    pub refined: Option<i64>,
    pub feature_side: Option<i64>,
    pub feature_rows: Option<i64>,
    pub field_sha256: Option<String>,
    pub queries: Option<i64>,
    pub surface: Option<SurfaceReport>,
    pub elapsed_ms: u64,
    pub gpu: GpuStageMemory,
    pub tensors: Vec<Observation>,
}
