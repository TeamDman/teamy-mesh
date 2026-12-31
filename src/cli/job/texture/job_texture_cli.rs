use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Apply six-view PBR textures to a completed Kandinsky geometry job.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct JobTextureArgs {
    /// Geometry-only job ID. Reuses the same shape, seed, source and output folder.
    #[facet(args::named)]
    pub id: String,
}
impl JobTextureArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        Ok(CliOutput::facet(
            client.add_textures(&self.id.parse()?, cancel)?,
        ))
    }
}
