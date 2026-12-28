use arbitrary::Arbitrary;
use facet::Facet;

/// The four distinct flow networks in each TRELLIS.2 diffusion file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Facet, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Stage {
    Structure,
    Shape512,
    Shape1024,
    Texture,
}
