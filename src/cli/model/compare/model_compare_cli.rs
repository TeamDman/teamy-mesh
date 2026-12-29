use crate::cli::output::CliOutput;
use crate::model::DecodeComparison;
use arbitrary::Arbitrary;
use eyre::Result;
use eyre::bail;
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
    pub reference: Option<String>,
    /// Synthetic CUDA trace directory made by model trace --capture decoders.
    #[facet(args::named)]
    pub capture: Option<String>,
    /// Alternatively, use the saved surface directory of another native run.
    #[facet(args::named)]
    pub peer_surface: Option<String>,
    /// Matching native material directory. Both peers must use the same root grid.
    #[facet(args::named)]
    pub peer_appearance: Option<String>,
}

impl ModelCompareArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let surface = self.surface.as_ref();
        let appearance = self.appearance.as_ref();
        let result = match (
            self.reference,
            self.capture,
            self.peer_surface,
            self.peer_appearance,
        ) {
            (None, Some(root), None, None) => {
                DecodeComparison::captured(surface, appearance, root.as_ref(), cancel)?
            }
            (Some(packet), None, None, None) => {
                DecodeComparison::read(surface, appearance, packet.as_ref(), cancel)?
            }
            (None, None, Some(peer), Some(texture)) => DecodeComparison::peers(
                surface,
                appearance,
                peer.as_ref(),
                texture.as_ref(),
                cancel,
            )?,
            _ => {
                bail!(
                    "Choose --capture, --reference, or both --peer-surface and --peer-appearance"
                );
            }
        };
        Ok(CliOutput::facet(result))
    }
}
