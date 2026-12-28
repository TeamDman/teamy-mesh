use arbitrary::Arbitrary;
use facet::Facet;

/// Two independent attention paths for checking numerical drift on CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Arbitrary, Facet)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Attention {
    #[default]
    Sdpa,
    Explicit,
}
