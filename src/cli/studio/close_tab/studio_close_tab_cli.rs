use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Close one resource tab.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioCloseTabArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// Tab ID.
    #[facet(args::named)]
    pub tab: String,
}
impl StudioCloseTabArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        self.target
            .invoke(&client, Action::CloseTab(self.tab), cancel)
    }
}
