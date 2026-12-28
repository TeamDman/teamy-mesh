use arbitrary::Arbitrary;
use facet::Facet;

/// Sparse VAE output. The last pass consumes the exact four surface subdivisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Arbitrary, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum DecodeTarget {
    Cascade,
    Surface,
    Texture,
}
