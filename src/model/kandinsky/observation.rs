use super::super::Comparison;
use super::TensorInfo;
use facet::Facet;

#[derive(Debug, Clone, Facet, PartialEq)]
pub struct Observation {
    pub name: String,
    pub tensor: TensorInfo,
    pub comparison: Option<Comparison>,
}
