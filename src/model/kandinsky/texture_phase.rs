use arbitrary::Arbitrary;
use facet::Facet;

/// An independently replayable six-view texture stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum TexturePhase {
    /// Rendered maps and a source cutout to six posterior samples.
    Encode,
    /// Run the 28-block transformer and 20-step Euler schedule.
    Sample,
    /// Step-20 diffusion latent to six-view colors and material parameters.
    Decode,
}
impl TexturePhase {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Encode => "encode",
            Self::Decode => "decode",
            Self::Sample => "sample",
        }
    }
}
