use crate::reconstruction::UvReport;
use facet::Facet;

/// Pre-raster statistics. Texture coverage is measured by the bake.
#[derive(Debug, Facet)]
pub struct ChartReport {
    pub regions: usize,
    pub projected: usize,
    pub conformal: usize,
    pub splits: usize,
}
impl From<UvReport> for ChartReport {
    fn from(value: UvReport) -> Self {
        Self {
            regions: value.regions,
            projected: value.projected,
            conformal: value.conformal,
            splits: value.splits,
        }
    }
}
