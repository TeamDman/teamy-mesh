use arbitrary::Arbitrary;
use facet::Facet;

/// Sample the matte color from one pixel of the original image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Corner {
    #[default]
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}
impl Corner {
    pub(super) fn point(self, w: u32, h: u32) -> (u32, u32) {
        match self {
            Self::TopLeft => (0, 0),
            Self::TopRight => (w - 1, 0),
            Self::BottomLeft => (0, h - 1),
            Self::BottomRight => (w - 1, h - 1),
        }
    }
}
