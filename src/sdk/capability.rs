use super::Task;
use facet::Facet;
#[derive(Clone, Debug, Facet)]
pub struct Capability {
    pub capability: Task,
    pub ready: bool,
    pub model: Option<String>,
    pub reason: Option<String>,
}
