use super::Geometry;
use crate::studio::Action;
use facet::Facet;
#[derive(Debug, Clone, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Operation {
    Edit(Action),
    Snapshot,
    Show,
    Hide,
    Resize(Geometry),
    Capture,
    Close,
}
