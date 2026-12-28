use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Record the eight synthetic test tensors and the resulting GLB on an
/// idle profile. Requires the existing offline rootless GPU reference.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelTraceArgs {
    /// Original synthetic tea caddy PNG. Any other file digest fails before startup.
    #[facet(args::named)]
    pub image: String,
    /// New directory under an existing local folder.
    #[facet(args::named)]
    pub output: String,
    /// Additionally record sampled components from the synthetic structure model.
    #[facet(args::named, default)]
    pub operators: bool,
}
impl ModelTraceArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let trace = Client::local()?.trace_caddy_diagnostic(
            self.image.as_ref(),
            self.output.as_ref(),
            self.operators,
            |phase| {
                tracing::info!(phase, "Synthetic reference trace");
                Ok(())
            },
            cancel,
        )?;
        Ok(CliOutput::facet(trace))
    }
}
