use crate::cli::output::CliOutput;
use crate::model::Role;
use crate::model::inspect;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Inspect local weights without allocating a model or using a GPU.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelInspectArgs {
    /// One of dino, turbo, stock, shape or texture.
    #[facet(args::named)]
    pub role: Role,
    /// Include matching tensor names, dimensions and byte ranges.
    #[facet(args::named)]
    pub prefix: Option<String>,
    /// Read the whole file and verify its qualified digest.
    #[facet(args::named, default)]
    pub verify: bool,
}
impl ModelInspectArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> eyre::Result<CliOutput> {
        let config = Client::local()?.configuration()?;
        let report = inspect(
            &config,
            self.role,
            self.prefix.as_deref(),
            self.verify,
            |p| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Checking model"),
            cancel,
        )?;
        Ok(CliOutput::facet(report))
    }
}
