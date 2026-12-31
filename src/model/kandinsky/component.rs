use arbitrary::Arbitrary;
use facet::Facet;
/// Independently loadable checkpoint sets.
#[derive(Clone, Copy, Debug, Facet, Arbitrary, PartialEq, Eq)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Component {
    Encoder,
    Geometry,
    Texture,
}
impl Component {
    pub const ALL: [Self; 3] = [Self::Encoder, Self::Geometry, Self::Texture];
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Encoder => "encoder",
            Self::Geometry => "geometry",
            Self::Texture => "texture",
        }
    }
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Encoder => "DINOv3 ViT-H+/16",
            Self::Geometry => "Geometry",
            Self::Texture => "Six-view texture",
        }
    }
}
