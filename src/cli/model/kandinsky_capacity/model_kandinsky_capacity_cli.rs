use crate::cli::output::CliOutput;
use crate::model::kandinsky::Component;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Read component-specific capacity without acquiring a lease or loading weights.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyCapacityArgs {
    /// Encoder, model-offloaded geometry or sequentially offloaded texture.
    #[facet(args::named)]
    pub component: Component,
    /// Use the native worker's lower hard allocation limit. Default reports the isolated reference.
    #[facet(args::named, default)]
    pub native: bool,
}
impl ModelKandinskyCapacityArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        Ok(CliOutput::facet(if self.native {
            Client::local()?.kandinsky_native_capacity(self.component, cancel)?
        } else {
            Client::local()?.kandinsky_capacity(self.component, cancel)?
        }))
    }
}
