use super::Backend;
use super::JobId;
use super::Variant;
use facet::Facet;
#[derive(Clone, Debug, Facet, Default, PartialEq, Eq)]
pub struct WorkerStatus {
    pub running: bool,
    pub generation: String,
    pub pid: u32,
    pub backend: Backend,
    pub active: Option<JobId>,
    pub loaded: Option<Variant>,
    pub capacity: usize,
    pub idle_seconds: u64,
    pub stopping: bool,
    pub reason: Option<String>,
}
