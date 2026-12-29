use super::Contour;
use super::Exporter;
use super::MaterialSampling;
use super::Postprocess;
use super::Reduction;
use super::Settings;
use arbitrary::Arbitrary;
use facet::Facet;

/// Rust surface settings independent of seed, flow weights, resolution and export size.
#[derive(Clone, Copy, Debug, Facet, PartialEq, Eq, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum SurfacePreset {
    /// Original contour, no trimming, quadric reduction and vertex baking.
    Standard,
    /// Close narrow gaps, trim small parts, smooth, then reduce and bake from the volume.
    Closing,
    /// Fit a solid graph cut, trim and smooth, then reduce and bake from the volume.
    Solid,
    /// Graph cut with a narrow band sampled from the eight closest triangle centroids.
    Band,
}
impl SurfacePreset {
    #[must_use]
    pub const fn apply(self, mut current: Settings) -> Settings {
        current.exporter = Exporter::Rust;
        match self {
            Self::Standard => {
                current.contour = Contour::Tetrahedra;
                current.postprocess = Postprocess::None;
                current.reduction = Reduction::Quadric;
                current.material_sampling = MaterialSampling::Vertex;
            }
            Self::Closing | Self::Solid | Self::Band => {
                current.contour = if matches!(self, Self::Band) {
                    Contour::Band
                } else if matches!(self, Self::Solid) {
                    Contour::Solid
                } else {
                    Contour::Closing
                };
                current.postprocess = Postprocess::TrimSmooth;
                current.reduction = Reduction::Midpoint;
                current.material_sampling = MaterialSampling::Volume;
            }
        }
        current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::Backend;
    use crate::sdk::Preset;
    use crate::sdk::Variant;

    #[test]
    fn size_and_surface_presets_are_independent_on_native_workers() {
        let selected = Settings {
            variant: Variant::Stock,
            seed: 43,
            ..Settings::default()
        }
        .for_backend(Backend::NativeCpu);
        let detail = Preset::Detail.apply(selected);
        let closed = SurfacePreset::Closing.apply(detail);
        assert_eq!(
            closed,
            Preset::Detail.apply(SurfacePreset::Closing.apply(selected))
        );
        assert_eq!(closed.postprocess, Postprocess::TrimSmooth);
        assert_eq!(closed.material_sampling, MaterialSampling::Volume);
        assert_eq!(closed.reduction, Reduction::Midpoint);
        assert_eq!(closed.contour, Contour::Closing);
        assert_eq!(SurfacePreset::Standard.apply(closed), detail);
        let solid = SurfacePreset::Solid.apply(detail);
        assert_eq!(
            solid,
            Settings {
                contour: Contour::Solid,
                ..closed
            }
        );
        assert_eq!(SurfacePreset::Standard.apply(solid), detail);
        assert_eq!(SurfacePreset::Closing.apply(solid), closed);
        let band = SurfacePreset::Band.apply(detail);
        assert_eq!(
            band,
            Settings {
                contour: Contour::Band,
                ..solid
            }
        );
        assert_eq!(SurfacePreset::Solid.apply(band), solid);
        assert_eq!(SurfacePreset::Standard.apply(band), detail);
        let _ = closed
            .validate_for(Backend::Reference)
            .expect_err("Native surface preset on a reference worker");
    }
}
