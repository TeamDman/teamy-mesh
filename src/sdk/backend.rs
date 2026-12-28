use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Default, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Backend {
    #[default]
    Reference,
    NativeCpu,
    Inspect,
}
impl Backend {
    #[must_use]
    pub const fn generates(self) -> bool {
        matches!(self, Self::Reference | Self::NativeCpu)
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::NativeCpu => "native-cpu",
            Self::Inspect => "inspect",
        }
    }
}
