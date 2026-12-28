use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Default, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Backend {
    #[default]
    Reference,
    NativeCpu,
    NativeCuda,
    Inspect,
}
impl Backend {
    #[must_use]
    pub const fn generates(self) -> bool {
        matches!(self, Self::Reference | Self::NativeCpu | Self::NativeCuda)
    }

    #[must_use]
    pub const fn native(self) -> bool {
        matches!(self, Self::NativeCpu | Self::NativeCuda)
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::NativeCpu => "native-cpu",
            Self::NativeCuda => "native-cuda",
            Self::Inspect => "inspect",
        }
    }
}
