use crate::asset::ExportPart;
use crate::asset::ExportReceipt;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Audit and export a GLB or extract one of its two material maps. Never overwrites.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ExportArgs {
    /// Source static textured GLB.
    #[facet(args::named)]
    pub glb: String,
    /// New GLB or PNG destination.
    #[facet(args::named)]
    pub output: String,
    /// Choose model (default), indexed, base-color or metallic-roughness.
    /// Indexed only merges byte-identical native corners. It preserves UV seams.
    #[facet(args::named)]
    pub part: Option<ExportPart>,
}
impl ExportArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        Ok(CliOutput::facet(ExportReceipt::export(
            Path::new(&self.glb),
            Path::new(&self.output),
            self.part.unwrap_or_default(),
            cancel,
        )?))
    }
}
