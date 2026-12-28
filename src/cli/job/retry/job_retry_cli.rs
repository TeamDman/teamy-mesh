use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Create a distinct revision from the original staged source and settings.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct JobRetryArgs {
    /// Opaque ID returned by job submit.
    #[facet(args::named)]
    pub id: String,
}
impl JobRetryArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        Ok(CliOutput::facet(client.retry(&self.id.parse()?, cancel)?))
    }
}
