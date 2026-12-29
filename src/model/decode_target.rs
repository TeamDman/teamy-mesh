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

#[cfg(feature = "native-encoder")]
impl DecodeTarget {
    /// At most one read-only grid may be staged during a sparse convolution.
    pub(crate) const fn source_limit(self) -> usize {
        match self {
            Self::Cascade => 64 << 20,
            Self::Surface | Self::Texture => 448 << 20,
        }
    }
}
