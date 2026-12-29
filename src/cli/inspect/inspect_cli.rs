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
    /// Also check strict triangle-interior intersections and positive-area UV overlaps.
    #[facet(args::named, default)]
    pub overlaps: bool,
}
impl InspectArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let asset = Asset::open(Path::new(&self.glb), cancel)?;
        let audit = if self.overlaps {
            asset.inspect_overlaps(|p|tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Checking intersections"),cancel)?
        } else {
            asset.inspect(cancel)?
        };
        Ok(CliOutput::facet(audit))
    }
}
