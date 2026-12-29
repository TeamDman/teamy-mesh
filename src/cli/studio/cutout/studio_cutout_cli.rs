use crate::asset::Corner;
use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use crate::studio::CutoutChange;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

/// Preview, adjust or save the tab's solid-background cutout.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioCutoutArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// PNG to preview. Omit when adjusting an existing preview.
    #[facet(args::named)]
    pub image: Option<String>,
    /// Choose top-left, top-right, bottom-left or bottom-right.
    #[facet(args::named)]
    pub corner: Option<Corner>,
    /// Fully transparent RGB distance (default 12).
    #[facet(args::named)]
    pub tolerance: Option<u8>,
    /// Width of the soft edge (default 16). Use 0 for a hard edge.
    #[facet(args::named)]
    pub feather: Option<u8>,
    /// Save a new transparent PNG and select it for generation.
    #[facet(args::named)]
    pub output: Option<String>,
    /// Discard this tab's preview. No files are removed.
    #[facet(args::named, default)]
    pub clear: bool,
}
impl StudioCutoutArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let change = CutoutChange {
            image: self.image.map(absolute).transpose()?,
            corner: self.corner,
            tolerance: self.tolerance,
            feather: self.feather,
            output: self.output.map(absolute).transpose()?,
            clear: self.clear,
        };
        self.target
            .invoke(&Client::local()?, Action::Cutout(change), cancel)
    }
}
