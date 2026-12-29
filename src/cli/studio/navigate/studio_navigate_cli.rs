use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use crate::studio::Page;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Switch resource section or main page.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioNavigateArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// Select input, cutout, viewport, volume, topology, overlaps, textures, compare, timing, export-timing, jobs or setup.
    #[facet(args::named)]
    pub page: Page,
}
impl StudioNavigateArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        self.target
            .invoke(&client, Action::Navigate(self.page), cancel)
    }
}
