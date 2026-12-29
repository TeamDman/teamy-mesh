use arbitrary::Arbitrary;
use facet::Facet;

/// Explicit synthetic controls for tracking the device placement of
/// floating-point operations in the pinned `DINOv3` reference.
#[derive(Clone, Copy, Debug, Facet, PartialEq, Eq, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum DinoEvaluation {
    /// Compute positions, angles, sine and cosine on CUDA.
    Phase,
    /// Also compute the fixed inverse-frequency buffer on CUDA.
    Frequency,
    /// Only normalize the resized image channels on CUDA.
    Pixels,
    /// Compute both channel normalization and phases on CUDA.
    Inputs,
    /// Also preserve channels-last strides into the patch convolution.
    ChannelsLast,
}
#[cfg(feature = "native-encoder")]
impl DinoEvaluation {
    pub(super) fn phase(self) -> bool {
        self != Self::Pixels
    }

    pub(super) fn normalize(self) -> bool {
        matches!(self, Self::Pixels | Self::Inputs | Self::ChannelsLast)
    }
}
