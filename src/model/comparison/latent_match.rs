use facet::Facet;

/// Which of the two decoder input tensors had the same digest in both runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum LatentMatch {
    #[default]
    Unknown,
    Both,
    ShapeOnly,
    TextureOnly,
    Neither,
}
