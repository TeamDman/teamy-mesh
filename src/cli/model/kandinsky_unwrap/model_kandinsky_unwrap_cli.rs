use crate::asset::Asset;
use crate::cli::output::CliOutput;
use crate::model::kandinsky::bake::Layout;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Parameterize an untextured mesh for baking with the Rust normal-cone atlas.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyUnwrapArgs {
    /// Input geometry GLB.
    #[facet(args::named)]
    pub glb: String,
    /// New directory for points, faces, UVs and the layout receipt.
    #[facet(args::named)]
    pub output: String,
}
impl ModelKandinskyUnwrapArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let mesh = Asset::open(Path::new(&self.glb), cancel)?;
        let result = Layout::write(&mesh, Path::new(&self.output), cancel)?;
        Ok(CliOutput::facet(result))
    }
}
