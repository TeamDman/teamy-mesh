use crate::cli::model::assembly_input;
use crate::cli::output::CliOutput;
use crate::reconstruction::AssemblyRequest;
use crate::sdk::Contour;
use crate::sdk::Postprocess;
use crate::sdk::Reduction;
use crate::sdk::Settings;
use crate::sdk::UvMode;
use arbitrary::Arbitrary;
use eyre::Result;
use eyre::bail;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Remesh and project materials onto a new self-contained GLB using native Rust.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelAssembleArgs {
    /// Folder written by model decode --target surface.
    #[facet(args::named)]
    pub surface: Option<String>,
    /// Matching model decode --target texture folder.
    #[facet(args::named)]
    pub appearance: Option<String>,
    /// With both decoder folders, sample sparse colors from this matching 64³ occupancy file.
    #[facet(args::named)]
    pub occupancy: Option<String>,
    /// Alternatively, remesh an existing self-contained textured GLB.
    #[facet(args::named)]
    pub glb: Option<String>,
    /// Keep the original triangles, including open edges. Omit --remesh and --triangles.
    #[facet(args::named, default)]
    pub preserve: bool,
    /// Destination .glb file. Existing files are preserved.
    #[facet(args::named)]
    pub output: String,
    /// Target triangle count, default 20000. An odd target rounds down.
    #[facet(args::named)]
    pub triangles: Option<u32>,
    /// Square texture size in pixels, default 1024.
    #[facet(args::named)]
    pub texture: Option<u32>,
    /// Reconstruction resolution of 64, 128 (default), 256 or 512.
    #[facet(args::named)]
    pub remesh: Option<u32>,
    /// None (default), trim components below 1% of the largest by face count, or trim-smooth with 20 smoothing pairs.
    #[facet(args::named)]
    pub postprocess: Option<Postprocess>,
    /// Rust extraction. Tetrahedra (default), dual, closing (flood fill) or
    /// solid (experimental tetrahedral graph cut). Closing and solid both
    /// retract a one-cell shell by half a cell and may seal small openings.
    #[facet(args::named)]
    pub contour: Option<Contour>,
    /// Rust simplification. Quadric (default), checked quadric with crossing prevention,
    /// or midpoint. Checked and midpoint support up to one million extracted faces.
    #[facet(args::named)]
    pub reduction: Option<Reduction>,
    /// Rust UV mapping. Planar (default) or PEC with adaptive conformal charts and a multiscale bake.
    #[facet(args::named)]
    pub uv_mode: Option<UvMode>,
}

impl ModelAssembleArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let input =
            assembly_input::select(self.glb, self.surface, self.appearance, self.occupancy)?;
        if self.preserve
            && (self.triangles.is_some()
                || self.remesh.is_some()
                || self.contour.is_some()
                || self.reduction.is_some())
        {
            bail!(
                "Omit --triangles, --contour, --reduction and --remesh when preserving source geometry"
            );
        }
        let defaults = Settings::default();
        let request = AssemblyRequest {
            input,
            preserve: self.preserve,
            output: self.output.into(),
            triangles: self.triangles.unwrap_or(defaults.triangles),
            texture: self.texture.unwrap_or(defaults.texture),
            remesh: self.remesh.unwrap_or(defaults.remesh),
            contour: self.contour.unwrap_or_default(),
            reduction: self.reduction.unwrap_or_default(),
            uv_mode: self.uv_mode.unwrap_or_default(),
            postprocess: self.postprocess.unwrap_or_default(),
        };
        Ok(CliOutput::facet(request.assemble(
            |progress| tracing::info!(phase=%progress.phase,progress=%progress.label(),"GLB reconstruction"),
            cancel,
        )?))
    }
}
