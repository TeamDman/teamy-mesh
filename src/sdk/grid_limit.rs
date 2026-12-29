use crate::model::Stage;
use facet::Facet;
use std::error::Error;
use std::fmt;

/// A decoded occupancy grid exceeded the qualified size for the next sampler.
/// Counts are occupied cells, independent of the requested triangle budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
pub struct GridLimit {
    pub stage: Stage,
    pub occupied: usize,
    pub limit: usize,
}

impl fmt::Display for GridLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BF16 {:?} needs {} occupied cells. This input is limited to {}. Check the cutout or try a different seed.",
            self.stage, self.occupied, self.limit
        )
    }
}

impl Error for GridLimit {}
