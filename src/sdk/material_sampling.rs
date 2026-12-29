use arbitrary::Arbitrary;
use facet::Facet;

/// Source values for each projected material sample in the Rust exporter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum MaterialSampling {
    /// Barycentric interpolation on the corresponding raw source triangle.
    #[default]
    Vertex,
    /// Trilinear interpolation in the original sparse material volume.
    Volume,
}
