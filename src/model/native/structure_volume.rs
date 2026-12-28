use super::Comparison;
use super::StructureReport;
use super::comparison::values;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use std::fmt;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// A dense 64³ float32 logit grid plus the exact 0/1 occupancy at the chosen resolution.
pub struct StructureVolume {
    pub report: StructureReport,
    pub(super) logits: Vec<u8>,
    pub(super) occupancy: Vec<u8>,
}
impl fmt::Debug for StructureVolume {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructureVolume")
            .field("report", &self.report)
            .finish_non_exhaustive()
    }
}
impl StructureVolume {
    #[must_use]
    pub fn logits(&self) -> &[u8] {
        &self.logits
    }
    #[must_use]
    pub fn occupancy(&self) -> &[u8] {
        &self.occupancy
    }

    /// # Errors
    /// Checks both the raw logits and the thresholded mask. Missing or truncated files are errors.
    pub fn compare(&mut self, dir: &Path, cancel: &CancellationScope) -> Result<()> {
        let logits = file_io::read_limited(&dir.join("logits-64.f32"), self.logits.len(), cancel)?;
        let mask = file_io::read_limited(
            &dir.join(format!("occupancy-{}.u8", self.report.side)),
            self.occupancy.len(),
            cancel,
        )?;
        ensure!(
            mask.len() == self.occupancy.len() && mask.iter().all(|&b| b <= 1),
            "Expected one binary byte per voxel"
        );
        self.report.comparison = Some(Comparison::measure(&self.logits, &logits, cancel)?);
        self.report.differing_cells = Some(
            mask.iter()
                .zip(&self.occupancy)
                .filter(|(a, b)| a != b)
                .count(),
        );
        Ok(())
    }
    /// # Errors
    /// Preserves existing outputs. A partial publication retains its completed logit file.
    pub fn save(&mut self, dir: &Path, cancel: &CancellationScope) -> Result<()> {
        let logits = dir.join("logits-64.f32");
        let mask = dir.join(format!("occupancy-{}.u8", self.report.side));
        ensure!(
            !logits.try_exists()? && !mask.try_exists()?,
            "Choose an unused output destination"
        );
        self.report.logits_path = Some(file_io::write_new(&logits, &self.logits, cancel)?);
        self.report.occupancy_path = Some(file_io::write_new(&mask, &self.occupancy, cancel)?);
        Ok(())
    }
}

pub(super) fn occupancy(logits: &[u8], side: usize, cancel: &CancellationScope) -> Result<Vec<u8>> {
    ensure!(
        matches!(side, 32 | 64) && logits.len() == 64 * 64 * 64 * 4,
        "Unexpected structure grid"
    );
    let stride = 64 / side;
    let mut mask = vec![0; side.pow(3)];
    for (index, value) in values(logits).enumerate() {
        if index.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(
            value.is_finite(),
            "Non-finite decoder output at voxel {index}"
        );
        if value > 0.0 {
            let x = index / 4096;
            let y = index / 64 % 64;
            let z = index % 64;
            mask[((x / stride) * side + y / stride) * side + z / stride] = 1;
        }
    }
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::occupancy;
    use eyre::Result;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn max_pool_uses_only_strictly_positive_cells() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut grid = vec![0_u8; 64 * 64 * 64 * 4];
            for (index, value) in [
                (0, 1.0_f32),
                (1, -0.5),
                (4161, 0.5),
                (128, 0.25),
                (262_143, 0.125),
            ] {
                grid[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
            let coarse = occupancy(&grid, 32, &scope)?;
            assert_eq!(coarse.iter().copied().map(u32::from).sum::<u32>(), 3);
            assert_eq!((coarse[0], coarse[32], coarse[32767]), (1, 1, 1));
            let full = occupancy(&grid, 64, &scope)?;
            assert_eq!(full.iter().copied().map(u32::from).sum::<u32>(), 4);
            Ok(())
        })
    }
}
