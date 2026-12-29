use facet::Facet;

/// Receipt for the opt-in normal-cone atlas. Each rejected layout is
/// divided into two smaller patches, so final charts = regions + splits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Facet)]
pub struct UvReport {
    pub regions: usize,
    pub projected: usize,
    pub conformal: usize,
    pub splits: usize,
    pub covered_texels: usize,
    pub filled_texels: usize,
}
