use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Set explicit local weight paths or an existing Podman machine.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ConfigSetArgs {
    /// Public weight folder holding shape, texture and selected flow.
    #[facet(args::named)]
    pub weights: Option<String>,
    /// Your authorized `DINOv3` ViT-L/16 model.safetensors file.
    #[facet(args::named)]
    pub dino: Option<String>,
    /// Rootless Podman WSL machine. It must already be running.
    #[facet(args::named)]
    pub machine: Option<String>,
}
impl ConfigSetArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        eyre::ensure!(
            self.weights.is_some() || self.dino.is_some() || self.machine.is_some(),
            "Specify a setting"
        );
        let config = client.configuration()?.with_paths(
            self.weights.as_deref().map(Path::new),
            self.dino.as_deref().map(Path::new),
            self.machine,
        )?;
        Ok(CliOutput::facet(client.configure(Some(&config), cancel)?))
    }
}
