use crate::cli::output::CliOutput;
use crate::reconstruction::AssemblyInput;
use crate::reconstruction::AssemblyRequest;
use crate::sdk::Settings;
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
}

impl ModelAssembleArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let input = match (self.glb, self.surface, self.appearance, self.occupancy) {
            (Some(glb), None, None, None) => AssemblyInput::Glb(glb.into()),
            (None, Some(surface), Some(appearance), Some(occupancy)) => AssemblyInput::Volume {
                surface: surface.into(),
                appearance: appearance.into(),
                occupancy: occupancy.into(),
            },
            (None, Some(surface), Some(appearance), None) => AssemblyInput::Decoded {
                surface: surface.into(),
                appearance: appearance.into(),
            },
            _ => {
                bail!(
                    "Supply --glb alone or both --surface and --appearance with optional --occupancy"
                );
            }
        };
        if self.preserve && (self.triangles.is_some() || self.remesh.is_some()) {
            bail!("Omit --triangles and --remesh when preserving source geometry");
        }
        let defaults = Settings::default();
        let request = AssemblyRequest {
            input,
            preserve: self.preserve,
            output: self.output.into(),
            triangles: self.triangles.unwrap_or(defaults.triangles),
            texture: self.texture.unwrap_or(defaults.texture),
            remesh: self.remesh.unwrap_or(defaults.remesh),
        };
        Ok(CliOutput::facet(request.assemble(
            |progress| tracing::info!(phase=%progress.phase,progress=%progress.label(),"GLB reconstruction"),
            cancel,
        )?))
    }
}
