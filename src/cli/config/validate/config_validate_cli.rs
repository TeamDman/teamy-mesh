use crate::cli::output::CliOutput;
use crate::sdk::Client;
use crate::sdk::Variant;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Check local weight lengths against the pinned workflow without loading a model.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ConfigValidateArgs {
    /// Variant to check. Default turbo.
    #[facet(args::named)]
    pub variant: Option<Variant>,
}
impl ConfigValidateArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        let config = client.configuration()?;
        config.validate(self.variant.unwrap_or_default())?;
        Ok(CliOutput::facet(config))
    }
}
