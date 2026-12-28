use super::Backend;
use super::GpuStageMemory;
use super::JobId;
use super::Task;
use crate::asset::Inspection;
use facet::Facet;
use std::collections::BTreeMap;
use std::path::PathBuf;
#[derive(Clone, Debug, Facet, PartialEq)]
pub struct JobResult {
    pub version: u32,
    pub provider: String,
    pub capability: Task,
    pub id: JobId,
    pub model: String,
    #[facet(default)]
    pub backend: Option<Backend>,
    pub media_type: String,
    pub handle: String,
    pub path: PathBuf,
    pub sha256: String,
    pub review: Vec<String>,
    pub inspection: Inspection,
    /// Timings explicitly measured by the resident engine. Inspection jobs leave this empty.
    #[facet(default)]
    pub stage_seconds: BTreeMap<String, f64>,
    /// Private allocator measurements for the reference. Empty when unobserved.
    #[facet(default)]
    pub gpu_stages: Vec<GpuStageMemory>,
    pub worker_ms: Option<u64>,
    pub warm: Option<bool>,
    /// True when only export settings changed for the last resident CPU generation.
    #[facet(default)]
    pub reused_decode: Option<bool>,
}
