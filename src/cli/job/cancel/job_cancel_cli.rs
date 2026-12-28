use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Request cancellation of just this job. Check status for acknowledgement.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct JobCancelArgs {
    /// Opaque ID returned by job submit.
    #[facet(args::named)]
    pub id: String,
}
impl JobCancelArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        Ok(CliOutput::facet(client.cancel(&self.id.parse()?, cancel)?))
    }
}
