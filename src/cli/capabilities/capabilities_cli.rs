use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// List Teamy AI provider v1 capabilities. Does not start a worker or load weights.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct CapabilitiesArgs;
impl CapabilitiesArgs {
    #[expect(
        clippy::unused_self,
        reason = "Unit commands share the Figue invocation method of commands with fields"
    )]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        Ok(CliOutput::facet(Client::local()?.capabilities()?))
    }
}
