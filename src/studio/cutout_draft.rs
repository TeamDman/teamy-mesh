use crate::asset::Cutout;
use crate::asset::CutoutReport;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::PathBuf;
use teamy_cancellation::CancellationScope;

/// A digest-bound preview, separate from the tab's actual model input.
#[derive(Debug, Clone, Facet, PartialEq, Eq)]
pub struct CutoutDraft {
    pub image: PathBuf,
    pub report: CutoutReport,
}

impl CutoutDraft {
    pub(super) fn validate(&self) -> Result<()> {
        self.report.settings.validate()?;
        ensure!(
            self.image.is_absolute()
                && self.report.source_sha256.len() == 64
                && self
                    .report
                    .source_sha256
                    .bytes()
                    .all(|c| c.is_ascii_hexdigit())
                && self.report.output.is_none()
                && self.report.output_sha256.is_none()
                && self.report.output_bytes.is_none(),
            "Invalid saved cutout preview"
        );
        Ok(())
    }

    /// # Errors
    /// Reject a changed source or preview before displaying or saving it.
    pub fn render(&self, cancel: &CancellationScope) -> Result<Cutout> {
        self.validate()?;
        let result = Cutout::open(&self.image, self.report.settings, cancel)?;
        ensure!(
            result.report() == &self.report,
            "Source changed. Choose the PNG again"
        );
        Ok(result)
    }
}
