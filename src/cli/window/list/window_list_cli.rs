use crate::cli::output::CliOutput;
use crate::sdk::Client;
use crate::window::Windows;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// List active native and headless windows with their session IDs.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct WindowListArgs;
impl WindowListArgs {
    #[expect(
        clippy::unused_self,
        reason = "Unit commands share the Figue invocation method of commands with fields"
    )]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        Ok(CliOutput::facet(Windows::new(&client).list()?))
    }
}
