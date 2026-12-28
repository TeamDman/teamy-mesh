use arbitrary::Arbitrary;
use facet::Facet;
#[cfg(feature = "native-encoder")]
use tch::Kind;
/// Compute precision for BF16 checkpoints. File verification always uses original bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Arbitrary, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Precision {
    Bf16,
    #[default]
    F32,
}
#[cfg(feature = "native-encoder")]
impl Precision {
    pub(crate) const fn kind(self) -> Kind {
        match self {
            Self::Bf16 => Kind::BFloat16,
            Self::F32 => Kind::Float,
        }
    }
}
