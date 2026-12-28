use super::Exporter;
use super::Settings;
use arbitrary::Arbitrary;
use facet::Facet;
/// Shared generation presets. An explicit parameter always wins.
#[derive(Clone, Copy, Debug, Facet, PartialEq, Eq, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Preset {
    Iterate,
    Detail,
    Preview,
}

impl Preset {
    #[must_use]
    pub fn apply(self, current: Settings) -> Settings {
        if current.exporter == Exporter::Rust {
            let (triangles, remesh, texture) = match self {
                Self::Iterate => (20_000, 128, 1024),
                Self::Detail => (32_000, 256, 2048),
                Self::Preview => (8_000, 64, 512),
            };
            return Settings {
                triangles,
                texture,
                remesh,
                ..current
            };
        }
        let (exporter, triangles) = match self {
            Self::Iterate => (Exporter::Hybrid, 20_000),
            Self::Detail => (Exporter::Native, 20_000),
            Self::Preview => (Exporter::Voyager, 32_000),
        };
        Settings {
            exporter,
            triangles,
            variant: current.variant,
            seed: current.seed,
            ..Settings::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::Variant;
    #[test]
    fn preview_preserves_the_selected_model_and_seed() {
        let mut settings = Preset::Preview.apply(Settings {
            seed: 2_147_483_647,
            variant: Variant::Stock,
            ..Settings::default()
        });
        assert_eq!(settings.exporter, Exporter::Voyager);
        assert_eq!(settings.variant, Variant::Stock);
        assert_eq!(settings.triangles, 32_000);
        assert_eq!(settings.seed, 2_147_483_647);
        settings.advance_seed();
        assert_eq!(settings.seed, 0);
    }
}
