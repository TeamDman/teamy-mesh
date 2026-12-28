use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// List revisions and their job states, newest first.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct JobListArgs;
impl JobListArgs {
    #[expect(
        clippy::unused_self,
        reason = "Unit commands share the Figue invocation method of commands with fields"
    )]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        Ok(CliOutput::facet(client.list(cancel)?))
    }
}
