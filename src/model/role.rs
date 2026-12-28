use arbitrary::Arbitrary;
use facet::Facet;

/// One of the five locally qualified TRELLIS.2 files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Arbitrary, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Role {
    Dino,
    Turbo,
    Stock,
    Shape,
    Texture,
}
impl Role {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dino => "dino",
            Self::Turbo => "turbo",
            Self::Stock => "stock",
            Self::Shape => "shape",
            Self::Texture => "texture",
        }
    }
    pub(super) const fn tensor_count(self) -> usize {
        match self {
            Self::Dino => 415,
            Self::Turbo | Self::Stock => 2560,
            Self::Shape => 366,
            Self::Texture => 284,
        }
    }
    pub(super) const fn storage(self) -> (&'static str, usize) {
        match self {
            Self::Dino => ("F32", 4),
            _ => ("BF16", 2),
        }
    }
}
