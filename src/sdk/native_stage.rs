use crate::model::DecodeTarget;
use crate::model::Stage;
use arbitrary::Arbitrary;
use facet::Facet;

/// A fixed Turbo CUDA execution boundary. Callers can query any boundary.
/// Only the worker chooses which budget applies when running a graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum NativeStage {
    Pipeline,
    Dino,
    Structure,
    DecodeStructure,
    Shape512,
    DecodeCascade,
    Shape1024,
    DecodeSurface,
    Texture,
    DecodeTexture,
}

impl NativeStage {
    /// Maximum private allocator reserve in MiB from completed native caddy
    /// passes. Device contexts and other applications are accounted separately.
    #[must_use]
    pub const fn peak_mib(self) -> u32 {
        match self {
            Self::Dino => 1626,
            Self::Structure => 3196,
            Self::DecodeStructure => 580,
            Self::Shape512 => 2906,
            Self::DecodeCascade => 1578,
            Self::Pipeline | Self::Shape1024 => 3704,
            Self::DecodeSurface => 3138,
            Self::Texture => 3700,
            Self::DecodeTexture => 3134,
        }
    }
    /// Allow 25% for variation plus 256 MiB, then round up to a 256 MiB block.
    /// Budget this entire amount in addition to setup and safety reserves.
    #[must_use]
    pub const fn budget_mib(self) -> u32 {
        let measured = self.peak_mib();
        (measured + measured.div_ceil(4) + 256).div_ceil(256) * 256
    }

    /// Enforce the existing hard limits on the live allocator. A new maximum
    /// can increase the required free space without raising any process limit.
    #[must_use]
    pub const fn ceiling_mib(self) -> u32 {
        match self {
            Self::Dino | Self::DecodeCascade => 2304,
            Self::Structure | Self::Shape512 => 4096,
            Self::DecodeStructure => 1024,
            Self::DecodeSurface | Self::DecodeTexture => 4352,
            Self::Pipeline | Self::Shape1024 | Self::Texture => 5120,
        }
    }
}

impl From<Stage> for NativeStage {
    fn from(value: Stage) -> Self {
        match value {
            Stage::Structure => Self::Structure,
            Stage::Shape512 => Self::Shape512,
            Stage::Shape1024 => Self::Shape1024,
            Stage::Texture => Self::Texture,
        }
    }
}

impl From<DecodeTarget> for NativeStage {
    fn from(value: DecodeTarget) -> Self {
        match value {
            DecodeTarget::Cascade => Self::DecodeCascade,
            DecodeTarget::Surface => Self::DecodeSurface,
            DecodeTarget::Texture => Self::DecodeTexture,
        }
    }
}
