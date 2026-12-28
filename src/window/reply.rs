use super::Window;
use facet::Facet;
#[derive(Debug, Facet)]
pub struct Reply {
    pub window: Option<Window>,
    pub error: Option<String>,
}
