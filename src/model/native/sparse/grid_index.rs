//! Direct addressing for occupied 8³ blocks. Keep the allocation bounded
//! even on a synthetic grid with one voxel in every block. The fallback
//! preserves the original coordinate lookup and duplicate checks.
use super::grid::Grid;
use eyre::Result;
use eyre::ensure;
use std::collections::HashMap;
use teamy_cancellation::CancellationScope;

const EMPTY: u32 = u32::MAX;
const MAX_BLOCKS: usize = 131_072;

#[derive(Debug)]
pub(super) enum GridIndex {
    Blocks {
        side: u16,
        stride: usize,
        bases: Vec<u32>,
        cells: Vec<i32>,
    },
    Scattered(HashMap<[u16; 3], i32>),
}

#[inline]
fn address(stride: usize, point: [u16; 3]) -> (usize, usize) {
    let [x, y, z] = point.map(usize::from);
    let group = ((x / 8) * stride + y / 8) * stride + z / 8;
    let cell = (x % 8) * 64 + (y % 8) * 8 + z % 8;
    (group, cell)
}

impl GridIndex {
    pub(super) fn new(grid: &Grid, cancel: &CancellationScope) -> Result<Self> {
        Self::bounded(grid, MAX_BLOCKS, cancel)
    }

    fn bounded(grid: &Grid, limit: usize, cancel: &CancellationScope) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let side = grid.side;
        ensure!((1..=1024).contains(&side), "Unexpected sparse grid extent");
        let stride = usize::from(side).div_ceil(8);
        let mut bases = vec![EMPTY; stride.pow(3)];
        let mut count = 0;
        for (row, &point) in grid.xyz.iter().enumerate() {
            if row % 4096 == 0 {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                point.iter().all(|&v| v < side),
                "Out-of-range sparse coordinate"
            );
            let (group, _) = address(stride, point);
            if bases[group] == EMPTY {
                if count == limit {
                    return Self::scattered(grid, cancel);
                }
                bases[group] = u32::try_from(count * 512)?;
                count += 1;
            }
        }
        cancel.bail_if_cancelled()?;
        let mut cells = vec![-1; count * 512];
        for (row, &point) in grid.xyz.iter().enumerate() {
            if row % 4096 == 0 {
                cancel.bail_if_cancelled()?;
            }
            let (group, cell) = address(stride, point);
            let idx = bases[group] as usize + cell;
            ensure!(cells[idx] == -1, "Duplicated cell in the sparse grid");
            cells[idx] = i32::try_from(row)?;
        }
        Ok(Self::Blocks {
            side,
            stride,
            bases,
            cells,
        })
    }

    fn scattered(grid: &Grid, cancel: &CancellationScope) -> Result<Self> {
        let mut map = HashMap::with_capacity(grid.xyz.len());
        for (row, &point) in grid.xyz.iter().enumerate() {
            if row % 4096 == 0 {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                point.iter().all(|&axis| axis < grid.side)
                    && map.insert(point, i32::try_from(row)?).is_none(),
                "Out-of-range or duplicated cell in the sparse grid"
            );
        }
        Ok(Self::Scattered(map))
    }

    #[inline]
    pub(super) fn get(&self, point: [u16; 3]) -> Option<&i32> {
        match self {
            Self::Blocks {
                side,
                stride,
                bases,
                cells,
            } => {
                if point[0] >= *side || point[1] >= *side || point[2] >= *side {
                    return None;
                }
                let (group, cell) = address(*stride, point);
                let base = bases[group];
                if base == EMPTY {
                    return None;
                }
                let id = &cells[base as usize + cell];
                (*id >= 0).then_some(id)
            }
            Self::Scattered(map) => map.get(&point),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn block_edges_agree_with_the_scattered_table_for_every_cell() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let grid = Grid {
                side: 19,
                xyz: vec![
                    [8, 7, 8],
                    [18, 18, 18],
                    [0, 0, 0],
                    [7, 7, 7],
                    [8, 8, 8],
                    [16, 6, 10],
                    [1, 2, 3],
                    [8, 8, 7],
                ],
            };
            let direct = GridIndex::new(&grid, &scope)?;
            let table = GridIndex::bounded(&grid, 1, &scope)?;
            assert!(matches!(direct, GridIndex::Blocks { .. }));
            assert!(matches!(table, GridIndex::Scattered(_)));
            for x in 0..21 {
                for y in 0..21 {
                    for z in 0..21 {
                        let p = [x, y, z];
                        assert_eq!(direct.get(p), table.get(p));
                    }
                }
            }
            assert_eq!(direct.get([u16::MAX, 0, 0]), None);
            for limit in [0, MAX_BLOCKS] {
                for point in [[7, 7, 7], [0, 19, 1], [u16::MAX, 0, 1]] {
                    let mut invalid = grid.clone();
                    invalid.xyz.push(point);
                    let _ = GridIndex::bounded(&invalid, limit, &scope).expect_err("invalid grid");
                }
            }
            Ok(())
        })
    }
}
