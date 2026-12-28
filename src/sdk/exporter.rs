use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Default, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Exporter {
    #[default]
    Hybrid,
    Native,
    Voyager,
    Rust,
}
impl Exporter {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Native => "native",
            Self::Voyager => "voyager",
            Self::Rust => "rust",
        }
    }
}
