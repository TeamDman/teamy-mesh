use super::Geometry;
use crate::asset::FacePair;
use crate::asset::Inspection;
use crate::preview::ViewComparison;
use crate::sdk::JobVolume;
use crate::studio::Snapshot;
use facet::Facet;

/// A live application session, independent of the host process ID.
#[derive(Clone, Debug, Facet)]
pub struct Window {
    pub id: String,
    pub pid: u32,
    pub headless: bool,
    pub visible: bool,
    pub geometry: Geometry,
    pub state: Snapshot,
    pub inspection: Option<Inspection>,
    /// Visible detail only. Cleared on leaving the intersections page.
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub pair: Option<FacePair>,
    /// Receipt of the visible intermediate volume. Mutually exclusive with inspection.
    #[facet(default)]
    pub volume: Option<JobVolume>,
    /// Current full-projection statistics, independent of the visible split.
    #[facet(default)]
    pub comparison: Option<ViewComparison>,
    pub error: Option<String>,
}
