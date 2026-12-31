use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Prepare the current `Kandinsky3D` image and preview the geometry canvas.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioPrepareArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
}
impl StudioPrepareArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        self.target.invoke(&client, Action::Prepare, cancel)
    }
}
