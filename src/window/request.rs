use super::Operation;
use facet::Facet;
#[derive(Debug, Facet)]
pub struct Request {
    pub window: String,
    pub revision: Option<u64>,
    pub operation: Operation,
}
