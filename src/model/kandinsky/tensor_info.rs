use facet::Facet;

/// Contiguous little-endian data. No object deserialization or executable graph.
#[derive(Debug, Clone, Facet, PartialEq, Eq)]
pub struct TensorInfo {
    pub shape: Vec<i64>,
    pub dtype: String,
    pub sha256: String,
}
