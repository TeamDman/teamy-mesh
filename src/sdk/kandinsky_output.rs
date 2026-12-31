use arbitrary::Arbitrary;
use facet::Facet;

/// A textured job requires both model stages. Failure never falls back to
/// the geometry-only artifact.
#[derive(Clone, Copy, Debug, Facet, Arbitrary, PartialEq, Eq, Default)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum KandinskyOutput {
    /// Generate an indexed shape without material.
    #[default]
    Geometry,
    /// Generate the shape and two PBR maps via six views.
    Textured,
}
