use crate::cli::model::assembly_input;
use crate::cli::output::CliOutput;
use crate::reconstruction::BakeRequest;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Bake a surface's materials onto the indexed geometry of another GLB.
/// Inputs must share a Y-up world frame. The target defines the UV layout
/// and texture dimensions. Existing files are never overwritten.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelBakeArgs {
    /// Source surface decoder folder. Requires --appearance.
    #[facet(args::named)]
    pub surface: Option<String>,
    /// Source material decoder folder. Requires --surface.
    #[facet(args::named)]
    pub appearance: Option<String>,
    /// Use the source 64³ mask for trilinear sampling from the sparse grid.
    #[facet(args::named)]
    pub occupancy: Option<String>,
    /// Alternatively, use an existing textured GLB as the material source.
    #[facet(args::named)]
    pub glb: Option<String>,
    /// Aligned target GLB whose geometry, UVs and normals are retained.
    #[facet(args::named)]
    pub onto: String,
    /// New .glb file with projected maps.
    #[facet(args::named)]
    pub output: String,
}

impl ModelBakeArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let request = BakeRequest {
            input: assembly_input::select(self.glb, self.surface, self.appearance, self.occupancy)?,
            onto: self.onto.into(),
            output: self.output.into(),
        };
        Ok(CliOutput::facet(request.bake(
            |progress|tracing::info!(phase=%progress.phase,progress=%progress.label(),"Material bake"),
            cancel,
        )?))
    }
}
