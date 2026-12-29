use arbitrary::Arbitrary;
use eyre::Result;
use eyre::ensure;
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

impl Precision {
    // The discarded half has 16 bits. The retained low bit breaks midpoint
    // ties toward the even neighbour. Nonfinite inputs and overflows are refused.
    pub(crate) fn round_bf16(value: f32) -> Result<f32> {
        ensure!(value.is_finite(), "Nonfinite tensor component");
        let raw = value.to_bits();
        let bias = 0x7fff + ((raw >> 16) & 1);
        let result = f32::from_bits((raw + bias) & 0xffff_0000);
        ensure!(result.is_finite(), "Tensor component overflows bf16");
        Ok(result)
    }
}
