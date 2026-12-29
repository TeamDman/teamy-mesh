use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use crate::studio::ControlMode;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Choose how much of the Rust export form to show in this tab.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioControlsArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// Basic shows the surface preset and UV mode. Advanced adds the individual surface parameters.
    #[facet(args::named)]
    pub mode: ControlMode,
}
impl StudioControlsArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        self.target
            .invoke(&client, Action::Controls(self.mode), cancel)
    }
}
