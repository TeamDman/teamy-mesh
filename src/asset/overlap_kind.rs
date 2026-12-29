#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OverlapKind {
    Crossing,
    Coplanar,
    Uv,
}
