use crate::cli::output::CliOutput;
use crate::reconstruction::BakeComparison;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Compare RGB, metallic and roughness bytes on identical indexed meshes.
/// Reports UV-covered texels and filled gaps separately. No models are loaded.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelCompareBakeArgs {
    /// Original aligned GLB.
    #[facet(args::named)]
    pub reference: String,
    /// Locally baked GLB with the same geometry, UVs and dimensions.
    #[facet(args::named)]
    pub native: String,
}

impl ModelCompareBakeArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        Ok(CliOutput::facet(BakeComparison::compare(
            Path::new(&self.reference),
            Path::new(&self.native),
            cancel,
        )?))
    }
}
