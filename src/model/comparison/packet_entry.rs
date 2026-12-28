use facet::Facet;

#[derive(Facet)]
pub(super) struct PacketEntry {
    pub(super) sha256: String,
    pub(super) size: usize,
    pub(super) shape: Vec<usize>,
}
