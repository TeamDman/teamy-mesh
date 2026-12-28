use crate::cli::output::CliOutput;
use crate::model::DecodeComparison;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Diagnose native sparse decoder differences without loading a model.
/// The strict result is in passed. Aligned metrics include only shared cells.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelCompareArgs {
    /// Folder written by model decode --target surface.
    #[facet(args::named)]
    pub surface: String,
    /// Matching model decode --target texture folder.
    #[facet(args::named)]
    pub appearance: String,
    /// Binary detail or fixture packet from the isolated CPU comparison.
    #[facet(args::named)]
    pub reference: String,
}

impl ModelCompareArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        Ok(CliOutput::facet(DecodeComparison::read(
            self.surface.as_ref(),
            self.appearance.as_ref(),
            self.reference.as_ref(),
            cancel,
        )?))
    }
}
