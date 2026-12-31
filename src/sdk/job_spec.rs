use super::GeometrySource;
use super::JobId;
use super::Settings;
use super::Task;
use facet::Facet;
use std::path::PathBuf;
/// Private, durable submission metadata. No source path goes to the resident runtime.
#[derive(Clone, Debug, Facet)]
pub struct JobSpec {
    pub task: Task,
    pub settings: Settings,
    pub input_sha256: String,
    pub output: Option<PathBuf>,
    pub created_utc_ms: i64,
    pub generation: String,
    /// The first submission in this explicit native retry chain. Independent
    /// submissions always have separate checkpoint stores.
    #[facet(default)]
    pub recovery_id: Option<JobId>,
    /// Optional, immutable parent of an explicitly requested texture revision.
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub geometry_source: Option<GeometrySource>,
}
