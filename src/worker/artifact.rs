use crate::sdk::GpuStageMemory;
use std::collections::BTreeMap;
/// Bytes arriving at the native audit boundary, irrespective of origin.
#[derive(Debug)]
pub(crate) struct Artifact {
    pub bytes: Vec<u8>,
    pub stage_seconds: BTreeMap<String, f64>,
    pub gpu_stages: Vec<GpuStageMemory>,
    pub worker_ms: Option<u64>,
    pub warm: Option<bool>,
    pub reused_decode: Option<bool>,
}
