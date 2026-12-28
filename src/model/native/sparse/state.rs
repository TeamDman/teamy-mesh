use super::grid::Grid;
use super::neighbors::Neighbors;
use eyre::Result;
use eyre::ensure;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct State {
    pub(super) features: Tensor,
    pub(super) grid: Grid,
    pub(super) neighbors: Neighbors,
}

impl State {
    pub(super) fn new(grid: Grid, features: Tensor, cancel: &CancellationScope) -> Result<Self> {
        ensure!(
            features.size2()?.0 == i64::try_from(grid.xyz.len())?,
            "Grid and sparse features disagree"
        );
        let neighbors = Neighbors::new(&grid, cancel)?;
        Ok(Self {
            features,
            grid,
            neighbors,
        })
    }
}
