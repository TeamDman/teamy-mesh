use arbitrary::Arbitrary;
use facet::Facet;

/// Retention policy for the deferred `Kandinsky3D` texture blocks.
/// Both policies use the same BF16 tensors and CUDA residency limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum TextureCache {
    /// Keep converted blocks in spare host memory for this sampling stage.
    #[default]
    Auto,
    /// Re-read each deferred block from the verified checkpoint every step.
    Stream,
}
