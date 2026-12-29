use crate::sdk::Contour;
use crate::sdk::Exporter;
use crate::sdk::MaterialSampling;
use crate::sdk::Postprocess;
use crate::sdk::Preset;
use crate::sdk::Reduction;
use crate::sdk::Settings;
use crate::sdk::SurfacePreset;
use crate::sdk::UvMode;
use crate::sdk::Variant;
use arbitrary::Arbitrary;
use facet::Facet;
use figue as args;

/// TRELLIS generation settings.
#[derive(Facet, Arbitrary, Debug, PartialEq, Default)]
#[facet(rename_all = "kebab-case")]
pub struct SettingsArgs {
    /// Apply iterate, detail or preview before explicit overrides. Keeps the current seed and variant.
    #[facet(args::named)]
    pub preset: Option<Preset>,
    /// Rust surface recipe independent of size. Standard restores the original settings.
    /// Closing and solid trim and smooth, reduce by midpoint and sample the
    /// decoder volume. Closing uses flood fill. Solid uses a graph cut.
    #[facet(args::named)]
    pub surface_preset: Option<SurfacePreset>,
    /// Advance the seed by one, wrapping after 2147483647.
    #[facet(args::named, default)]
    pub next_seed: bool,
    /// Flow weights. Default turbo.
    #[facet(args::named)]
    pub variant: Option<Variant>,
    /// Use rust for all native workers, including both BF16 choices. Reference supports hybrid (default), native and voyager.
    #[facet(args::named)]
    pub exporter: Option<Exporter>,
    /// Generation seed from 0 to 2147483647. Default 42.
    #[facet(args::named)]
    pub seed: Option<u32>,
    /// Target triangles from 1 to 2147483647. Default 20000.
    #[facet(args::named)]
    pub triangles: Option<u32>,
    /// Atlas side in pixels. 512, 1024 (default), 2048 or 4096.
    #[facet(args::named)]
    pub texture: Option<u32>,
    /// Remeshing grid. 64, 128 (default), 256 or 512.
    #[facet(args::named)]
    pub remesh: Option<u32>,
    /// Rust only. None (default), trim below 1% of the largest component, or trim-smooth with 20 smoothing pairs.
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
    /// Rust material bake. Interpolate vertex values (default) or sample the decoder volume.
    #[facet(args::named)]
    pub material_sampling: Option<MaterialSampling>,
    /// Generation cascade resolution. Only the qualified 1024 route is accepted.
    #[facet(args::named)]
    pub resolution: Option<u32>,
}
impl SettingsArgs {
    pub(crate) fn update(&self, s: Settings) -> eyre::Result<Settings> {
        eyre::ensure!(
            !(self.next_seed && self.seed.is_some()),
            "Select --seed or --next-seed"
        );
        eyre::ensure!(
            self.surface_preset.is_none() || self.exporter.is_none_or(|e| e == Exporter::Rust),
            "Surface presets need --exporter rust"
        );
        let s = self.surface_preset.map_or(s, |p| p.apply(s));
        let mut s = self.preset.map_or(s, |p| p.apply(s));
        if self.next_seed {
            s.advance_seed();
        }
        Settings {
            variant: self.variant.unwrap_or(s.variant),
            exporter: self.exporter.unwrap_or(s.exporter),
            seed: self.seed.unwrap_or(s.seed),
            triangles: self.triangles.unwrap_or(s.triangles),
            remesh: self.remesh.unwrap_or(s.remesh),
            contour: self.contour.unwrap_or(s.contour),
            reduction: self.reduction.unwrap_or(s.reduction),
            uv_mode: self.uv_mode.unwrap_or(s.uv_mode),
            material_sampling: self.material_sampling.unwrap_or(s.material_sampling),
            postprocess: self.postprocess.unwrap_or(s.postprocess),
            texture: self.texture.unwrap_or(s.texture),
            resolution: self.resolution.unwrap_or(s.resolution),
        }
        .validate()
    }
}
