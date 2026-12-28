use crate::model::DecodeReport;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

/// Index the four decoder subdivisions without a dense 1024³ table. Each
/// entry packs the index of its first child above the eight occupancy bits.
pub(super) struct SparseVolume {
    roots: Vec<u32>,
    levels: [Vec<u32>; 4],
    colors: Vec<[f32; 6]>,
}

impl SparseVolume {
    pub(super) fn new(
        mask: &[u8],
        guide: Vec<Vec<u8>>,
        colors: Vec<[f32; 6]>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            mask.len() == 64 * 64 * 64 && guide.len() == 4,
            "Expected a 64³ mask and four subdivisions"
        );
        let mut roots = vec![u32::MAX; mask.len()];
        let mut next = 0_u32;
        for (i, &active) in mask.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            ensure!(active <= 1, "Expected a binary root mask");
            if active != 0 {
                roots[i] = next;
                next += 1;
            }
        }
        ensure!((1..=32_768).contains(&next), "Invalid root count");
        let mut levels = from_fn(|_| Vec::new());
        for (level, flags) in levels.iter_mut().zip(guide) {
            ensure!(
                flags.len() == next as usize,
                "Unexpected material subdivision"
            );
            level.try_reserve_exact(flags.len())?;
            next = 0;
            for (i, f) in flags.into_iter().enumerate() {
                if i.is_multiple_of(4096) {
                    cancel.bail_if_cancelled()?;
                }
                level.push((next << 8) | u32::from(f));
                next += f.count_ones();
                ensure!(
                    next as usize <= DecodeReport::MAX_OUTPUT_CELLS,
                    "Unexpected material cell count"
                );
            }
        }
        ensure!(
            next > 0 && colors.len() == next as usize,
            "Material count and guide disagree"
        );
        Ok(Self {
            roots,
            levels,
            colors,
        })
    }

    /// Look up Y-up grid cells. The network's stored mask and child order
    /// are Z-up. A reflected integer cell i maps to 1023-i, including edges.
    #[expect(
        clippy::cast_sign_loss,
        reason = "Only nonnegative 10-bit coordinates survive the bounds check"
    )]
    fn get(&self, cell: [i32; 3]) -> Option<&[f32; 6]> {
        if !cell.iter().all(|v| (0..1024).contains(v)) {
            return None;
        }
        let [x, z, y] = cell.map(|c| c as u32);
        let y = 1023 - y;
        let root = ((x >> 4) * 64 + (y >> 4)) * 64 + (z >> 4);
        let mut row = self.roots[root as usize];
        if row == u32::MAX {
            return None;
        }
        for (bit, level) in (0..4).rev().zip(&self.levels) {
            let entry = level[row as usize];
            let child = ((x >> bit) & 1) | (((y >> bit) & 1) << 1) | (((z >> bit) & 1) << 2);
            let marker = 1_u32 << child;
            if entry & marker == 0 {
                return None;
            }
            row = (entry >> 8) + (entry & (marker - 1)).count_ones();
        }
        Some(&self.colors[row as usize])
    }

    pub(super) fn sample(&self, point: [f32; 3]) -> [f32; 5] {
        self.grid_sample(point.map(|v| (v + 0.5) * 1024.0))
    }

    /// Normalize over occupied neighbours only. Empty support falls back to
    /// the nearest present center in a radius-two box, in xyz tie order.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "Bounded grid queries span 1024 cells"
    )]
    fn grid_sample(&self, q: [f32; 3]) -> [f32; 5] {
        let mut result = [0.0; 5];
        if !q.iter().all(|v| (-2.0..1026.0).contains(v)) {
            return result;
        }
        let lower = q.map(|v| (v - 0.5).floor() as i32);
        let mut sum = 0.0_f32;
        for corner in 0..8 {
            let cell = from_fn(|i| lower[i] + ((corner >> (2 - i)) & 1));
            let Some(values) = self.get(cell) else {
                continue;
            };
            let mut w = 1.0;
            for k in 0..3 {
                w *= (1.0 - (cell[k] as f32 + 0.5 - q[k]).abs()).max(0.0);
            }
            sum += w;
            for (out, value) in result.iter_mut().zip(values) {
                *out += w * value;
            }
        }
        if sum > 0.0 {
            return result.map(|v| v / sum.max(1e-12));
        }
        let [x, y, z] = q.map(|v| v.floor() as i32);
        let mut nearest = f32::INFINITY;
        for a in x - 2..=x + 2 {
            for b in y - 2..=y + 2 {
                for c in z - 2..=z + 2 {
                    let cell = [a, b, c];
                    if let Some(values) = self.get(cell) {
                        let distance = (0..3).map(|k| (cell[k] as f32 + 0.5 - q[k]).powi(2)).sum();
                        if distance < nearest {
                            nearest = distance;
                            result.copy_from_slice(&values[..5]);
                        }
                    }
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn trilinear_remaps_xyz_and_renormalizes_partial_cells() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut mask = vec![0; 64 * 64 * 64];
            mask[(3 * 64 + 5) * 64 + 7] = 1;
            let guide = vec![vec![1], vec![1], vec![1], vec![255]];
            let colors = (0_u8..8)
                .map(|i| {
                    [
                        f32::from(i & 1),
                        f32::from((i >> 2) & 1),
                        f32::from(1 - ((i >> 1) & 1)),
                        0.75,
                        0.25,
                        1.0,
                    ]
                })
                .collect();
            let volume = SparseVolume::new(&mask, guide, colors, &scope)?;
            // x = 48..49, y = 112..113, z = 942..943 after conversion.
            assert_eq!(
                volume.grid_sample([48.75, 113.0, 943.25]),
                [0.25, 0.5, 0.75, 0.75, 0.25]
            );
            assert_eq!(
                volume.grid_sample([48.25, 113.0, 943.25]),
                [0.0, 0.5, 0.75, 0.75, 0.25]
            );
            assert_eq!(
                volume.grid_sample([51.5, 113.5, 943.5]),
                [1.0, 1.0, 1.0, 0.75, 0.25]
            );
            assert_eq!(volume.grid_sample([52.5, 113.5, 943.5]), [0.0; 5]);
            assert_eq!(volume.grid_sample([-3.0, 0.0, 0.0]), [0.0; 5]);
            Ok(())
        })
    }

    #[test]
    fn matches_isolated_volume_samples() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut mask = vec![0; 64 * 64 * 64];
            mask[(3 * 64 + 5) * 64 + 7] = 1;
            mask[(4 * 64 + 4) * 64 + 9] = 1;
            let guide = vec![vec![1, 128], vec![1, 128], vec![1, 128], vec![255, 173]];
            let colors = (0_u8..13)
                .map(|i| {
                    from_fn(|column| {
                        let c = u8::try_from(column).unwrap();
                        f32::from((3 * i + 5 * c + i * c) % 17) / 16.0
                    })
                })
                .collect();
            let volume = SparseVolume::new(&mask, guide, colors, &scope)?;
            let expected: Vec<[f32; 8]> =
                facet_json::from_str(include_str!("../../reference/interpolation.json"))?;
            assert_eq!(expected.len(), 26);
            for (i, row) in expected.iter().enumerate() {
                let actual = volume.grid_sample([row[0], row[1], row[2]]);
                for (channel, (value, target)) in actual.into_iter().zip(&row[3..]).enumerate() {
                    assert!(
                        (value - target).abs() <= 0.000_002,
                        "row {i}, channel {channel}, got {value}, expected {target}"
                    );
                }
            }
            Ok(())
        })
    }

    #[test]
    fn rank_follows_sparse_siblings_and_rejects_inconsistent_counts() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut mask = vec![0; 64 * 64 * 64];
            mask[0] = 1;
            mask[262_143] = 1;
            let guide = vec![vec![1, 128], vec![1, 128], vec![1, 128], vec![1, 129]];
            let values = vec![[0.2; 6], [0.4; 6], [0.8; 6]];
            let volume = SparseVolume::new(&mask, guide.clone(), values.clone(), &scope)?;
            assert_eq!(volume.get([0, 0, 1023]), Some(&values[0]));
            assert_eq!(volume.get([1022, 1022, 1]), Some(&values[1]));
            assert_eq!(volume.get([1023, 1023, 0]), Some(&values[2]));
            assert!(volume.get([1024, 1023, 0]).is_none());
            assert!(SparseVolume::new(&mask, guide.clone(), vec![[0.5; 6]], &scope).is_err());
            mask[0] = 2;
            assert!(SparseVolume::new(&mask, guide, values, &scope).is_err());
            Ok(())
        })
    }
}
