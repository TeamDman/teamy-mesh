use crate::cli::output::CliOutput;
use crate::reconstruction::ContourComparison;
use crate::reconstruction::ContourRepeat;
use arbitrary::Arbitrary;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Replay the final signed contour, sheet split, cleanup and reduction.
/// Reads a verified synthetic recording without a model or GPU context.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelCompareContourArgs {
    /// Directory recorded by model trace --capture contour.
    #[facet(args::named)]
    pub reference: String,
    /// Also construct the native field from a matching --capture decoders folder.
    #[facet(args::named)]
    pub decoders: Option<String>,
    /// Measure differences between two export-only captures from identical decoder packets.
    /// This mode compares the references directly. Omit --decoders.
    #[facet(args::named)]
    pub peer: Option<String>,
}

impl ModelCompareContourArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let reference = Path::new(&self.reference);
        if let Some(path) = self.peer {
            ensure!(self.decoders.is_none(), "Use either --peer or --decoders");
            return Ok(CliOutput::facet(ContourRepeat::measure(
                reference,
                Path::new(&path),
                cancel,
            )?));
        }
        let result = if let Some(path) = self.decoders {
            ContourComparison::with_decoders(reference, Path::new(&path), cancel)?
        } else {
            ContourComparison::measure(reference, cancel)?
        };
        Ok(CliOutput::facet(result))
    }
}
