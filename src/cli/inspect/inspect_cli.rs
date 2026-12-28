use crate::asset::Asset;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Inspect a self-contained textured GLB. Review warnings are returned even on success.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct InspectArgs {
    /// A static indexed GLB containing base color and metallic-roughness PNG maps.
    #[facet(args::named)]
    pub glb: String,
}
impl InspectArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let asset = Asset::open(Path::new(&self.glb), cancel)?;
        Ok(CliOutput::facet(asset.inspect(cancel)?))
    }
}
