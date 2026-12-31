use super::JobAction;
use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Open a revision or apply a Jobs action by ID.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioJobArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// Mesh job ID.
    #[facet(args::named)]
    pub id: String,
    /// Open (default), setup, retry, fresh, add-textures or cancel.
    #[facet(args::named)]
    pub action: Option<JobAction>,
}
impl StudioJobArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        let action = self.action.unwrap_or_default().operation(self.id.parse()?);
        self.target.invoke(&client, action, cancel)
    }
}
