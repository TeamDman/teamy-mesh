use crate::asset::SourceImage;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Inspect exactly which pixels would enter native conditioning.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct PrepareArgs {
    /// Transparent source PNG.
    #[facet(args::named)]
    pub image: String,
    /// Conditioning side length, 512 or 1024 (default).
    #[facet(args::named)]
    pub resolution: Option<u32>,
    /// New destination PNG. Omit for metadata and raw pixel digest only.
    #[facet(args::named)]
    pub output: Option<String>,
}
impl PrepareArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let source = SourceImage::open(Path::new(&self.image), cancel)?;
        let prepared = source.prepare(self.resolution.unwrap_or(1024), cancel)?;
        let report = if let Some(path) = self.output {
            prepared.save(Path::new(&path), cancel)?
        } else {
            prepared.report
        };
        Ok(CliOutput::facet(report))
    }
}
