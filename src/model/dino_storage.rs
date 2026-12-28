use arbitrary::Arbitrary;
use facet::Facet;

/// Reference-compatible FP16 parameter rounding or original full precision.
/// Both run CPU operations and return activation tensors in float32.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Arbitrary, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum DinoStorage {
    #[default]
    F16,
    F32,
}
