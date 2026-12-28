use super::super::sampling::coordinates;
use crate::model::DecodeReport;
use eyre::Result;
use eyre::ensure;
use std::collections::HashMap;
use teamy_cancellation::CancellationScope;

/// Active cells in model order. The first grid is lexicographic xyz. The four
/// following grids preserve parent order with x in the least significant bit.
#[derive(Clone, Debug)]
pub(super) struct Grid {
    pub(super) side: u16,
    pub(super) xyz: Vec<[u16; 3]>,
}

impl Grid {
    pub(super) fn from_mask(mask: &[u8], side: u16, cancel: &CancellationScope) -> Result<Self> {
        let cells = coordinates(mask, usize::from(side), cancel)?;
        let xyz = cells
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[x, y, z]| -> Result<[u16; 3]> {
                Ok([u16::try_from(x)?, u16::try_from(y)?, u16::try_from(z)?])
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            xyz.len() <= if side == 32 { 16000 } else { 32768 },
            "Too many sparse input cells"
        );
        Ok(Self { side, xyz })
    }

    pub(super) fn index(&self, cancel: &CancellationScope) -> Result<HashMap<[u16; 3], i32>> {
        let mut map = HashMap::with_capacity(self.xyz.len());
        for (row, &point) in self.xyz.iter().enumerate() {
            if row % 4096 == 0 {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                point.iter().all(|&axis| axis < self.side)
                    && map.insert(point, i32::try_from(row)?).is_none(),
                "Out-of-range or duplicated cell in the sparse grid"
            );
        }
        Ok(map)
    }

    pub(super) fn refine(
        &self,
        flags: &[u8],
        cancel: &CancellationScope,
    ) -> Result<(Self, Vec<i32>)> {
        ensure!(
            self.side <= 512 && flags.len() == self.xyz.len(),
            "Unexpected subdivision layout"
        );
        let total = flags.iter().map(|m| m.count_ones() as usize).sum::<usize>();
        let side = self.side * 2;
        let limit = match side {
            0..=128 => 131_072,
            129..=256 => 524_288,
            257..=512 => 1_572_864,
            _ => DecodeReport::MAX_OUTPUT_CELLS,
        };
        ensure!(
            total > 0 && total <= limit,
            "Subdivision at {side}³ produced {total} cells. Expected 1..={limit}"
        );
        let mut xyz = Vec::with_capacity(total);
        let mut picks = Vec::with_capacity(total);
        for (row, (&[x, y, z], &mask)) in self.xyz.iter().zip(flags).enumerate() {
            if row % 2048 == 0 {
                cancel.bail_if_cancelled()?;
            }
            for child in 0_u16..8 {
                if mask & (1 << child) != 0 {
                    xyz.push([
                        x * 2 + child % 2,
                        y * 2 + (child / 2) % 2,
                        z * 2 + child / 4,
                    ]);
                    picks.push(i32::try_from(row * 8 + usize::from(child))?);
                }
            }
        }
        Ok((Self { side, xyz }, picks))
    }

    /// The cascade quantizer uses floor((coord + 0.5) * 64 / 512), followed by
    /// lexicographic unique. A binary mask gives that exact order on the next scan.
    pub(super) fn cascade(&self, cancel: &CancellationScope) -> Result<Vec<u8>> {
        ensure!(self.side == 512, "Expected a 512³ shape grid");
        let mut mask = vec![0; 64 * 64 * 64];
        for (index, &cell) in self.xyz.iter().enumerate() {
            if index % 4096 == 0 {
                cancel.bail_if_cancelled()?;
            }
            let [x, y, z] = cell.map(|v| usize::from(v / 8));
            mask[(x * 64 + y) * 64 + z] = 1;
        }
        Ok(mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn bit_order_and_quantization_follow_coordinate_gather() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let parent = Grid {
                side: 256,
                xyz: vec![[3, 3, 3], [255, 255, 255]],
            };
            let (grid, picks) = parent.refine(&[0b0001_0111, 128], &scope)?;
            assert_eq!(grid.side, 512);
            assert_eq!(
                grid.xyz,
                [[6, 6, 6], [7, 6, 6], [6, 7, 6], [6, 6, 7], [511, 511, 511]]
            );
            assert_eq!(picks, [0, 1, 2, 4, 15]);
            let quantized = grid.cascade(&scope)?;
            assert_eq!(
                Grid::from_mask(&quantized, 64, &scope)?.xyz,
                [[0, 0, 0], [63, 63, 63]]
            );
            let _ = parent.refine(&[0, 0], &scope).expect_err("empty");
            let _ = parent.refine(&[1], &scope).expect_err("wrong mask count");
            Ok(())
        })
    }
}
