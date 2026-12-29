use arbitrary::Arbitrary;
use facet::Facet;

/// Native triangle simplification. All choices check edge links and orientation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Reduction {
    /// Accumulated float64 plane quadrics and a conservative collapse schedule.
    #[default]
    Quadric,
    /// Rebuild float32 plane costs each round and collapse mutually cheapest edge midpoints.
    Midpoint,
    /// Quadric costs with interior triangle crossing checks at each trial.
    Checked,
}
