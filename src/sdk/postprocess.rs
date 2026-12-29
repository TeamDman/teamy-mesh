use arbitrary::Arbitrary;
use facet::Facet;

/// Optional mesh cleanup after extraction, before simplification.
/// Applied only by the Rust exporter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Default, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Postprocess {
    /// Keep all extracted components, with no additional smoothing.
    #[default]
    None,
    /// Drop components below the pinned 1% face-count cutoff.
    Trim,
    /// Trim, then apply the pinned 20 pairs of Taubin smoothing passes.
    TrimSmooth,
}
