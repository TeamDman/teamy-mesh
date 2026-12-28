use crate::sdk::Exporter;
use crate::sdk::Preset;
use crate::sdk::Settings;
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
    /// Advance the seed by one, wrapping after 2147483647.
    #[facet(args::named, default)]
    pub next_seed: bool,
    /// Flow weights. Default turbo.
    #[facet(args::named)]
    pub variant: Option<Variant>,
    /// Use rust for native-cpu, native-cuda or native-cuda-full. Reference supports hybrid (default), native and voyager.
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
            texture: self.texture.unwrap_or(s.texture),
            resolution: self.resolution.unwrap_or(s.resolution),
        }
        .validate()
    }
}
