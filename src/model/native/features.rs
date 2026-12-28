use super::Comparison;
use super::TokenReport;
use crate::file_io;
use eyre::Result;
use std::fmt;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// CPU feature values, in C-contiguous little-endian float32 order.
pub struct Features {
    pub report: TokenReport,
    pub(super) bytes: Vec<u8>,
}
impl fmt::Debug for Features {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Features")
            .field("report", &self.report)
            .finish_non_exhaustive()
    }
}
impl Features {
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// # Errors
    /// Rejects a missing reference, mismatched dimensions or non-finite values.
    pub fn compare(&mut self, path: &Path, cancel: &CancellationScope) -> Result<()> {
        let reference = file_io::read_limited(path, self.bytes.len(), cancel)?;
        self.report.comparison = Some(Comparison::measure(&self.bytes, &reference, cancel)?);
        Ok(())
    }

    /// # Errors
    /// Writes a new file, preserving existing destinations on collisions or cancellation.
    pub fn save(&mut self, path: &Path, cancel: &CancellationScope) -> Result<()> {
        self.report.output = Some(file_io::write_new(path, &self.bytes, cancel)?);
        Ok(())
    }
}
