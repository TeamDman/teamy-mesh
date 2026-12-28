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
    /// All nine neural passes use the guarded GPU. Preparation, RNG,
    /// scheduling, sparse indexing and GLB publication stay on CPU.
    NativeCudaFull,
}
impl Backend {
    #[must_use]
    pub const fn generates(self) -> bool {
        matches!(self, Self::Reference) || self.native()
    }

    #[must_use]
    pub const fn native(self) -> bool {
        matches!(self, Self::NativeCpu) || self.cuda()
    }

    /// Includes the seven-pass and nine-pass native modes.
    #[must_use]
    pub const fn cuda(self) -> bool {
        matches!(self, Self::NativeCuda | Self::NativeCudaFull)
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::NativeCpu => "native-cpu",
            Self::NativeCuda => "native-cuda",
            Self::NativeCudaFull => "native-cuda-full",
            Self::Inspect => "inspect",
        }
    }
}
