use crate::model::kandinsky::Flow;
use facet::Facet;

/// Independent restartable diffusion trajectories.
#[derive(Clone, Copy, Debug, Facet, PartialEq, Eq)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Trajectory {
    Coarse,
    Detail,
    Texture,
}
impl From<Flow> for Trajectory {
    fn from(v: Flow) -> Self {
        match v {
            Flow::Coarse => Self::Coarse,
            Flow::Detail => Self::Detail,
        }
    }
}
impl Trajectory {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Coarse => "coarse",
            Self::Detail => "detail",
            Self::Texture => "texture",
        }
    }
}
