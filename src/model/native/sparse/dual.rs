use super::grid::Grid;
use crate::model::DecodeReport;
use crate::model::Precision;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// The learned dual grid predicts one vertex and three candidate edge crossings
/// per cell. Connectivity is kept in model order. Winding repair belongs to export.
#[derive(Debug)]
pub(super) struct Dual {
    pub(super) positions: Vec<[f32; 3]>,
    pub(super) faces: Vec<[u32; 3]>,
}

const QUADS: [[[u16; 3]; 3]; 3] = [
    [[0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 1, 0], [1, 1, 0], [1, 0, 0]],
];

impl Dual {
    pub(super) fn from_logits(
        grid: &Grid,
        logits: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        ensure!(
            logits.size2()? == (i64::try_from(grid.xyz.len())?, 7),
            "Expected seven dual-grid features"
        );
        let offsets = logits
            .f_narrow(1, 0, 3)?
            .f_sigmoid()?
            .f_mul_scalar(2.0)?
            .f_sub_scalar(0.5)?;
        let crossed = logits
            .f_narrow(1, 3, 3)?
            .f_gt(0)?
            .f_to_kind(logits.f_kind()?)?;
        let split = logits.f_narrow(1, 6, 1)?.f_softplus()?;
        let decoded = Tensor::f_cat(&[offsets, crossed, split], 1)?
            .f_to_kind(Kind::Float)?
            .f_to_device(Device::Cpu)?
            .f_contiguous()?;
        let mut values = vec![0_f32; decoded.numel()];
        decoded.f_copy_data(&mut values, decoded.numel())?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "Non-finite dual-grid parameters"
        );
        Self::assemble(
            grid,
            values.as_chunks::<7>().0,
            logits.device().is_cuda() && logits.f_kind()? == Kind::BFloat16,
            cancel,
        )
    }

    fn assemble(
        grid: &Grid,
        features: &[[f32; 7]],
        round_products: bool,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let map = grid.index(cancel)?;
        let side = f32::from(grid.side);
        let mut positions = Vec::with_capacity(grid.xyz.len());
        let mut faces = Vec::new();
        for (index, (&point, row)) in grid.xyz.iter().zip(features).enumerate() {
            if index % 2048 == 0 {
                cancel.bail_if_cancelled()?;
            }
            let axis = |i: usize| (f32::from(point[i]) + row[i]) / side - 0.5;
            // TRELLIS is Z-up and glTF is Y-up.
            positions.push([axis(0), axis(2), -axis(1)]);
            for (i, ring) in QUADS.iter().enumerate() {
                if row[3 + i] <= 0.0 {
                    continue;
                }
                let [cell_x, cell_y, cell_z] = point;
                let [Some(b), Some(c), Some(d)] = ring
                    .map(|[dx, dy, dz]| map.get([cell_x + dx, cell_y + dy, cell_z + dz]).copied())
                else {
                    continue;
                };
                ensure!(
                    faces.len() <= DecodeReport::MAX_RAW_TRIANGLES - 2,
                    "Surface exceeds raw triangle budget"
                );
                let a = u32::try_from(index)?;
                let [b, c, d] = [u32::try_from(b)?, u32::try_from(c)?, u32::try_from(d)?];
                let score = |j: u32| features[j as usize][6];
                // The input tensor controls the product dtype. Rounding
                // each product before the comparison can turn a strict
                // inequality into a tie. Ties select the second diagonal.
                let product = |s, t| -> Result<f32> {
                    let value = score(s) * score(t);
                    if round_products {
                        Precision::round_bf16(value)
                    } else {
                        Ok(value)
                    }
                };
                if product(a, c)? > product(b, d)? {
                    faces.extend([[a, b, c], [a, c, d]]);
                } else {
                    faces.extend([[a, b, d], [d, b, c]]);
                }
            }
        }
        ensure!(
            !faces.is_empty(),
            "The decoder returned no complete surface quads"
        );
        Ok(Self { positions, faces })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn preserves_axis_order_and_chooses_both_learned_diagonals() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let grid = Grid {
                side: 4,
                xyz: vec![[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
            };
            let mut feats = [[0.5, 0.5, 0.5, 1., 1., 1., 1.]; 4];
            let one = Dual::assemble(&grid, &feats, false, &scope)?;
            assert_eq!(one.faces, [[0, 1, 3], [3, 1, 2]]);
            assert!((one.positions[1][1] + 0.125).abs() < 1e-6);
            assert!((one.positions[3][2] - 0.125).abs() < 1e-6);
            feats[0][6] = 2.0;
            assert_eq!(
                Dual::assemble(&grid, &feats, false, &scope)?.faces,
                [[0, 1, 2], [0, 2, 3]]
            );
            // (1 + 1/128)^2 is just above (1 + 2/128) before BF16 rounding.
            feats[0][6] = 1.007_812_5;
            feats[2][6] = 1.007_812_5;
            feats[1][6] = 1.015_625;
            assert_eq!(
                Dual::assemble(&grid, &feats, false, &scope)?.faces,
                [[0, 1, 2], [0, 2, 3]]
            );
            assert_eq!(
                Dual::assemble(&grid, &feats, true, &scope)?.faces,
                [[0, 1, 3], [3, 1, 2]]
            );
            feats[0][3] = 0.;
            let _ = Dual::assemble(&grid, &feats, false, &scope).expect_err("no crossing");
            Ok(())
        })
    }
}
