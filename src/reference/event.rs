use super::trace_part::TracePart;
use crate::sdk::GpuStageMemory;
use facet::Facet;
use std::collections::BTreeMap;
/// Only explicit protocol records can advance a job. stderr never supplies progress.
#[derive(Debug, Facet)]
pub(super) struct Event {
    pub phase: String,
    #[facet(default)]
    pub trace_part: Option<TracePart>,
    #[facet(default)]
    pub length: Option<usize>,
    #[facet(default)]
    pub worker_ms: Option<u64>,
    #[facet(default)]
    pub warm: Option<bool>,
    /// CUDA stages block on the host before entering the reference operation.
    #[facet(default)]
    pub gate_reserved_mib: Option<u32>,
    #[facet(default)]
    pub error: Option<String>,
    #[facet(default)]
    pub stages: BTreeMap<String, f64>,
    #[facet(default)]
    pub gpu_stages: Vec<GpuStageMemory>,
}
