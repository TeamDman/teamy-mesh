use facet::Facet;
/// Offset is relative to the data section, just like the file format.
#[derive(Clone, Debug, PartialEq, Eq, Facet)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub length: usize,
}
