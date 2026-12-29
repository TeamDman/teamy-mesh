use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

/// Five linear channels and the original coverage weight. During reduction,
/// channels contain weighted sums. The return pass fills only empty samples.
#[derive(Debug)]
pub(super) struct TexelGrid {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) texels: Vec<[f32; 6]>,
}

impl TexelGrid {
    pub(super) fn new(width: usize, height: usize) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&width) && (1..=4096).contains(&height),
            "Expected maps up to 4096 pixels per axis"
        );
        let count = width * height;
        let mut texels = Vec::new();
        texels.try_reserve_exact(count)?;
        texels.resize(count, [0.; 6]);
        Ok(Self {
            width,
            height,
            texels,
        })
    }

    fn smaller(&self, cancel: &CancellationScope) -> Result<Self> {
        let mut coarse = Self::new(self.width.div_ceil(2), self.height.div_ceil(2))?;
        for (y, row) in self.texels.chunks_exact(self.width).enumerate() {
            cancel.bail_if_cancelled()?;
            for (x, source) in row.iter().enumerate() {
                let dest = &mut coarse.texels[y / 2 * coarse.width + x / 2];
                for (sum, term) in dest.iter_mut().zip(source) {
                    *sum += 0.25 * term;
                }
            }
        }
        Ok(coarse)
    }

    // Texel centers align at (x + 0.5) / 2 - 0.5. The nearest coarse
    // center has weight 3/4 and the one to its left or right has 1/4.
    fn expand(&self, x: usize, y: usize) -> [f32; 5] {
        let axis = |p: usize, side: usize| {
            let center = p / 2;
            let other = if p.is_multiple_of(2) {
                center.saturating_sub(1)
            } else {
                (center + 1).min(side - 1)
            };
            (center, other)
        };
        let (column, adjacent_column) = axis(x, self.width);
        let (line, adjacent_line) = axis(y, self.height);
        from_fn(|c| {
            let row = |j: usize| {
                let cells = &self.texels[j * self.width..];
                0.75 * cells[column][c] + 0.25 * cells[adjacent_column][c]
            };
            0.75 * row(line) + 0.25 * row(adjacent_line)
        })
    }

    pub(super) fn fill(&mut self, cancel: &CancellationScope) -> Result<()> {
        cancel.bail_if_cancelled()?;
        let coarse = if self.width == 1 && self.height == 1 {
            None
        } else {
            let mut smaller = self.smaller(cancel)?;
            smaller.fill(cancel)?;
            Some(smaller)
        };
        for (y, row) in self.texels.chunks_exact_mut(self.width).enumerate() {
            cancel.bail_if_cancelled()?;
            for (x, texel) in row.iter_mut().enumerate() {
                let weight = texel[5];
                if weight > 0. {
                    for channel in &mut texel[..5] {
                        *channel /= weight.max(1e-8);
                    }
                } else if let Some(level) = &coarse {
                    texel[..5].copy_from_slice(&level.expand(x, y));
                } else {
                    eyre::bail!("UV layout covers no texel centers");
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn filled_texels_keep_the_original_mask_and_weighted_color() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let mut grid = TexelGrid::new(4, 2)?;
            grid.texels[0] = [1., 0., 0., 0.5, 0.25, 1.];
            grid.texels[3] = [0., 1., 1., 0.5, 0.75, 1.];
            grid.fill(&cancel)?;
            assert_eq!(grid.texels[0], [1., 0., 0., 0.5, 0.25, 1.]);
            assert_eq!(grid.texels[1], [0.75, 0.25, 0.25, 0.5, 0.375, 0.]);
            assert_eq!(grid.texels[6], [0.25, 0.75, 0.75, 0.5, 0.625, 0.]);
            assert_eq!(grid.texels[7], [0., 1., 1., 0.5, 0.75, 0.]);
            Ok(())
        })
    }

    #[test]
    fn odd_dimensions_and_an_empty_level_are_bounded() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            for (w, h) in [(1, 7), (5, 1), (3, 9), (15, 16)] {
                let mut grid = TexelGrid::new(w, h)?;
                let _ = grid.fill(&cancel).expect_err("Empty atlas");
                grid.texels[w * h - 1] = [1.; 6];
                grid.fill(&cancel)?;
                assert!(
                    grid.texels
                        .iter()
                        .all(|p| p[..5].iter().all(|c| c.to_bits() == 1f32.to_bits()))
                );
            }
            let _ = TexelGrid::new(0, 4).expect_err("Zero width");
            let _ = TexelGrid::new(1, 4097).expect_err("Excess height");
            Ok(())
        })
    }
}
