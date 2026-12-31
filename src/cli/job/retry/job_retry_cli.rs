use crate::cli::output::CliOutput;
use crate::sdk::Client;
use crate::sdk::RetryMode;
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
    /// Skip checkpoints. Keep the original input, including any selected geometry.
    #[facet(args::named, default)]
    pub fresh: bool,
}
impl JobRetryArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        let mode = if self.fresh {
            RetryMode::Fresh
        } else {
            RetryMode::Resume
        };
        Ok(CliOutput::facet(client.retry_with_mode(
            &self.id.parse()?,
            mode,
            cancel,
        )?))
    }
}
