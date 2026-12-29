use arbitrary::Arbitrary;
use facet::Facet;

/// UV layout and texel coverage strategy in the native exporter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum UvMode {
    /// Dominant-axis charts with per-face islands on a difficult layout.
    #[default]
    Planar,
    /// Normal-cone segmentation, PCA or least squares conformal mapping, and multiscale fill.
    Pec,
}
