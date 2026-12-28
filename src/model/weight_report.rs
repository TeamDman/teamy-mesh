use super::Role;
use super::TensorInfo;
use crate::sdk::Progress;
use facet::Facet;
/// A verified digest is present only after reading the complete local file.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct WeightReport {
    pub role: Role,
    pub repository: String,
    pub revision: String,
    pub expected_sha256: String,
    pub verified_sha256: Option<String>,
    pub file_bytes: u64,
    pub header_bytes: u64,
    pub tensors: usize,
    pub elements: u64,
    pub dtype: String,
    pub selected: Vec<TensorInfo>,
    pub progress: Progress,
}
