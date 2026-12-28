use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Default, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Variant {
    #[default]
    Turbo,
    Stock,
}
impl Variant {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Turbo => "turbo",
            Self::Stock => "stock",
        }
    }
    #[must_use]
    pub const fn model(self) -> &'static str {
        match self {
            Self::Turbo => "trellis-2-turbo",
            Self::Stock => "trellis-2-stock",
        }
    }
}
