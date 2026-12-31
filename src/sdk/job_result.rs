use super::Backend;
use super::GeometrySource;
use super::GpuStageMemory;
use super::JobId;
use super::Task;
use crate::asset::Inspection;
use crate::reconstruction::ExportTiming;
use crate::reconstruction::PostprocessReport;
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
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub geometry_source: Option<GeometrySource>,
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
    /// True when only export settings changed for the last resident native generation.
    #[facet(default)]
    pub reused_decode: Option<bool>,
    /// True when the native exporter verified and reused the geometry index.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub reused_index: Option<bool>,
    /// True when the native exporter skipped extraction and reduction.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub reused_surface: Option<bool>,
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub postprocess: Option<PostprocessReport>,
    /// Timings within native GLB export. These intervals are already included in `stage_seconds`.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub export_timing: Option<ExportTiming>,
}
