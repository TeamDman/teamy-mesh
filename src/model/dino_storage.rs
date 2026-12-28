use arbitrary::Arbitrary;
use facet::Facet;

/// Reference-compatible FP16 parameter rounding or original full precision.
/// Both return float32 activation tensors. Only f16 storage is enabled for CUDA.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Arbitrary, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum DinoStorage {
    #[default]
    F16,
    F32,
}
