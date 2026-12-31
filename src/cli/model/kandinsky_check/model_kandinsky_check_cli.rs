use crate::cli::output::CliOutput;
use crate::model::kandinsky::Component;
use crate::model::kandinsky::Inventory;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Inspect the local `Kandinsky3D` assets without model allocation or downloads.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyCheckArgs {
    /// Check encoder, geometry or texture individually. Omit for all three.
    #[facet(args::named)]
    pub component: Option<Component>,
    /// Read all bytes and verify the pinned SHA-256 digests.
    #[facet(args::named, default)]
    pub verify: bool,
}
impl ModelKandinskyCheckArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let config = Client::local()?.configuration()?;
        let data = if self.verify {
            Inventory::verify(
                &config,
                self.component,
                |p| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Checking Kandinsky3D assets"),
                cancel,
            )?
        } else {
            let mut data = Inventory::discover(&config)?;
            data.retain(|v| self.component.is_none_or(|c| v.component == c));
            data
        };
        Ok(CliOutput::facet(data))
    }
}
