use facet::Facet;

/// A full BF16 decoder activation compared with the isolated synthetic
/// control. Rows refer to the sparse order at this operation.
#[derive(Clone, Debug, PartialEq, Eq, Facet)]
pub struct DecoderLayer {
    pub label: String,
    pub reference_rows: usize,
    pub native_rows: usize,
    pub columns: usize,
    pub reference_sha256: String,
    pub native_sha256: String,
    pub matches: bool,
}
