use super::ConditioningReport;
use facet::Facet;
/// Digests of the source canvas, encoder inputs and ordered patch positions.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct InputReport {
    pub source_sha256: String,
    /// Inclusive x0, y0, x1, y1 bounds on the 1024-square canvas before centering.
    pub foreground: [usize; 4],
    pub recentered: bool,
    pub canvas_sha256: String,
    pub half_sha256: String,
    pub coarse: ConditioningReport,
    pub detail: ConditioningReport,
}
