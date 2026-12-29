use super::Stage;
#[cfg(feature = "native-encoder")]
use crate::sdk::Backend;
use crate::sdk::GridLimit;
use arbitrary::Arbitrary;
use facet::Facet;

/// Recorded numerical evaluation. Standalone diagnostics use format 3.
/// BF16 workers own a fixed recipe. Format 4 stored the platform Gaussian
/// transform. Format 5 uses explicit fused arithmetic at the same seed.
/// Format 6 isolates the new BF16 sparse VAE and its input grid.
#[derive(Clone, Copy, Debug, Facet, PartialEq, Eq, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum StructureEvaluation {
    /// Build exponential frequencies, sine and cosine on the same device as the transformer.
    CudaClock,
    /// Also pair the negative and image branches in one guided evaluation.
    Paired,
    /// Also use one fused CUDA attention call for all query rows.
    FullAttention,
    /// Use the optional embedded warp kernel for both attention modules.
    Warp,
    /// Also keep all 4,096 structure positions in one MLP call.
    WarpMlp,
    /// Also apply the tensor Euler and guidance arithmetic on CUDA.
    WarpEuler,
    /// Also build sparse rotary phases on the accelerator.
    WarpSpatial,
    /// Build the sparse inverse frequencies on the accelerator, too.
    WarpFrequency,
    /// Keep the high-resolution activations on the CPU between guarded CUDA pages.
    WarpStream,
    /// Also zero-pad only the final, independent feed-forward projection page.
    WarpPadded,
    /// Use the full projection page for both feed-forward and final velocity.
    WarpFixed,
    /// As warp-euler, with explicit fused arithmetic in the CPU Gaussian draw.
    WarpEulerFma,
    /// As warp-spatial, with the same portable CPU Gaussian draw.
    WarpSpatialFma,
    /// As warp-fixed, with the same portable CPU Gaussian draw.
    WarpFixedFma,
    /// As warp-fixed-fma, retaining the two projected pages for self-attention on CUDA.
    WarpCachedFma,
    /// Also retain bounded BF16 residual pages on the device between blocks.
    WarpDeviceFma,
    /// Transpose two BF16 operand words per lane for the streamed 128-channel kernel.
    WarpPackedFma,
    /// Group up to eight independent 1,024-query pages in one paired launch.
    WarpBatchedFma,
}

#[cfg(feature = "native-encoder")]
impl StructureEvaluation {
    pub(super) fn fused_normal(self) -> bool {
        matches!(
            self,
            Self::WarpEulerFma
                | Self::WarpSpatialFma
                | Self::WarpFixedFma
                | Self::WarpCachedFma
                | Self::WarpDeviceFma
                | Self::WarpPackedFma
                | Self::WarpBatchedFma
        )
    }

    /// Page placement does not change the worker’s checkpoint arithmetic.
    /// A standalone experiment must explicitly request the device cache.
    pub(super) const fn cache_qkv(self, format: u32) -> bool {
        matches!(
            (self, format),
            (
                Self::WarpCachedFma
                    | Self::WarpDeviceFma
                    | Self::WarpPackedFma
                    | Self::WarpBatchedFma,
                3
            ) | (Self::WarpFixedFma, Self::BF16_VAE_FORMAT)
        )
    }

    pub(super) const fn cache_residual(self, format: u32) -> bool {
        matches!(
            (self, format),
            (
                Self::WarpDeviceFma | Self::WarpPackedFma | Self::WarpBatchedFma,
                3
            )
        )
    }

    pub(super) fn pairs_branches(self) -> bool {
        matches!(self, Self::Paired | Self::FullAttention) || self.uses_warp()
    }

    pub(super) fn uses_warp(self) -> bool {
        matches!(self, Self::Warp | Self::WarpMlp) || self.streamed() || self.tensor_euler()
    }
}

impl StructureEvaluation {
    pub(crate) const BF16_FORMAT: u32 = 5;
    pub(crate) const BF16_VAE_FORMAT: u32 = 6;

    #[cfg(feature = "native-encoder")]
    pub(crate) const fn worker_format(backend: Backend) -> Option<u32> {
        if backend.bf16_vae() {
            Some(Self::BF16_VAE_FORMAT)
        } else if backend.bf16_sampler() {
            Some(Self::BF16_FORMAT)
        } else {
            None
        }
    }
    pub(crate) const fn bf16_worker(stage: Stage) -> Self {
        match stage {
            Stage::Structure => Self::WarpEulerFma,
            Stage::Shape512 => Self::WarpSpatialFma,
            Stage::Shape1024 | Stage::Texture => Self::WarpFixedFma,
        }
    }

    // Earlier synthetic worker probes remain readable for comparisons.
    pub(crate) const fn prior_worker(stage: Stage) -> Self {
        match stage {
            Stage::Structure => Self::WarpEuler,
            Stage::Shape512 => Self::WarpSpatial,
            Stage::Shape1024 | Stage::Texture => Self::WarpFixed,
        }
    }

    // Match the old user-input bounds. Only the independently verified
    // synthetic masks may exercise the additional rows in the paged graph.
    pub(crate) fn grid_limit(stage: Stage, tokens: usize, mask: Option<&str>) -> Option<GridLimit> {
        let limit = match stage {
            Stage::Structure => return None,
            Stage::Shape512 if tokens == 3280 && mask == Some(Self::COARSE_GRID) => return None,
            Stage::Shape512 => 3269,
            Stage::Shape1024 | Stage::Texture
                if tokens == 13469 && mask == Some(Self::FINE_GRID) =>
            {
                return None;
            }
            Stage::Shape1024 | Stage::Texture => 13422,
        };
        (tokens > limit).then_some(GridLimit {
            stage,
            occupied: tokens,
            limit,
        })
    }

    pub(crate) fn worker_extent(stage: Stage, tokens: usize, mask: Option<&str>) -> bool {
        if stage == Stage::Structure {
            return tokens == 4096 && mask.is_none();
        }
        tokens > 0 && mask.is_some() && Self::grid_limit(stage, tokens, mask).is_none()
    }
    pub(crate) const COARSE_GRID: &str =
        "4050e04b6d7772d697d8a3cb38ed36589978182b6713b3bb0f691c4b909a92f9";
    pub(crate) const FINE_GRID: &str =
        "7b27485a124c3fa39ce4e25ffdf43c99e9350e1b76523907b55c6412f9fec201";

    pub(crate) fn supports(self, stage: Stage, tokens: usize) -> bool {
        match stage {
            Stage::Structure => !self.sparse_phases() && !self.streamed() && tokens == 4096,
            Stage::Shape512 => self.tensor_euler() && tokens == 3280,
            Stage::Shape1024 | Stage::Texture => self.streamed() && tokens == 13_469,
        }
    }

    pub(crate) fn streamed(self) -> bool {
        matches!(
            self,
            Self::WarpStream
                | Self::WarpPadded
                | Self::WarpFixed
                | Self::WarpFixedFma
                | Self::WarpCachedFma
                | Self::WarpDeviceFma
                | Self::WarpPackedFma
                | Self::WarpBatchedFma
        )
    }

    pub(super) fn tensor_euler(self) -> bool {
        matches!(self, Self::WarpEuler | Self::WarpEulerFma) || self.sparse_phases()
    }

    pub(super) fn sparse_phases(self) -> bool {
        matches!(
            self,
            Self::WarpSpatial | Self::WarpFrequency | Self::WarpSpatialFma
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "native-encoder")]
    fn device_cache_is_an_explicit_trial_or_the_vae_worker_only() {
        use StructureEvaluation as Eval;
        assert!(!Eval::WarpFixedFma.cache_qkv(3));
        assert!(!Eval::WarpFixedFma.cache_qkv(Eval::BF16_FORMAT));
        assert!(Eval::WarpFixedFma.cache_qkv(Eval::BF16_VAE_FORMAT));
        assert!(Eval::WarpCachedFma.cache_qkv(3));
        assert!(Eval::WarpDeviceFma.cache_residual(3));
        assert!(Eval::WarpPackedFma.cache_residual(3));
        assert!(Eval::WarpPackedFma.cache_qkv(3));
        assert!(Eval::WarpPackedFma.fused_normal());
        assert!(Eval::WarpBatchedFma.cache_qkv(3));
        assert!(Eval::WarpBatchedFma.cache_residual(3));
        assert!(Eval::WarpBatchedFma.fused_normal());
        assert!(!Eval::WarpBatchedFma.cache_qkv(Eval::BF16_VAE_FORMAT));
        assert!(!Eval::WarpPackedFma.cache_qkv(Eval::BF16_VAE_FORMAT));
        assert!(Eval::WarpDeviceFma.cache_qkv(3));
        assert!(!Eval::WarpDeviceFma.cache_qkv(Eval::BF16_VAE_FORMAT));
        assert!(!Eval::WarpCachedFma.cache_residual(3));
        assert!(!Eval::WarpCachedFma.cache_qkv(Eval::BF16_VAE_FORMAT));
        assert!(!Eval::WarpSpatialFma.cache_qkv(Eval::BF16_VAE_FORMAT));
    }

    #[test]
    fn worker_recipe_keeps_its_own_range_and_mode() {
        use StructureEvaluation as Eval;
        for (stage, limit, count, hash) in [
            (Stage::Shape512, 3269, 3280, Eval::COARSE_GRID),
            (Stage::Shape1024, 13422, 13469, Eval::FINE_GRID),
            (Stage::Texture, 13422, 13469, Eval::FINE_GRID),
        ] {
            assert!(!Eval::worker_extent(stage, 0, Some("other")));
            assert!(!Eval::worker_extent(stage, limit, None));
            assert!(Eval::worker_extent(stage, limit, Some("other")));
            assert_eq!(Eval::grid_limit(stage, count, Some(hash)), None);
            assert_eq!(
                Eval::grid_limit(stage, limit + 1, Some("other")),
                Some(GridLimit {
                    stage,
                    occupied: limit + 1,
                    limit
                })
            );
            assert!(!Eval::worker_extent(stage, limit + 1, Some("other")));
            assert!(Eval::worker_extent(stage, count, Some(hash)));
            assert!(!Eval::worker_extent(stage, count, None));
            assert!(!Eval::worker_extent(stage, count, Some("other")));
        }
        assert_eq!(Eval::bf16_worker(Stage::Texture), Eval::WarpFixedFma);
        assert_eq!(Eval::bf16_worker(Stage::Structure), Eval::WarpEulerFma);
        assert_eq!(Eval::prior_worker(Stage::Structure), Eval::WarpEuler);
        assert_eq!(Eval::prior_worker(Stage::Shape512), Eval::WarpSpatial);
        assert_eq!(Eval::prior_worker(Stage::Texture), Eval::WarpFixed);
        assert_eq!(Eval::BF16_FORMAT, 5);
        assert_eq!(Eval::BF16_VAE_FORMAT, 6);
        assert_eq!(Eval::bf16_worker(Stage::Shape512), Eval::WarpSpatialFma);
        assert!(Eval::worker_extent(Stage::Structure, 4096, None));
    }

    #[test]
    fn recorded_control_must_fit_the_measured_stage() {
        for mode in [
            StructureEvaluation::WarpSpatial,
            StructureEvaluation::WarpFrequency,
        ] {
            assert!(mode.supports(Stage::Shape512, 3280));
            assert!(!mode.supports(Stage::Structure, 4096));
            assert!(!mode.supports(Stage::Shape512, 3269));
            assert!(!mode.supports(Stage::Shape1024, 3280));
            assert!(!mode.supports(Stage::Texture, 3280));
        }
        assert!(StructureEvaluation::WarpEulerFma.supports(Stage::Structure, 4096));
        assert!(StructureEvaluation::WarpSpatialFma.supports(Stage::Shape512, 3280));
        assert!(StructureEvaluation::WarpFixedFma.supports(Stage::Texture, 13_469));
        assert!(!StructureEvaluation::WarpFixedFma.supports(Stage::Structure, 4096));
        assert!(StructureEvaluation::WarpCachedFma.supports(Stage::Shape1024, 13_469));
        assert!(StructureEvaluation::WarpCachedFma.supports(Stage::Texture, 13_469));
        assert!(StructureEvaluation::WarpPackedFma.supports(Stage::Texture, 13_469));
        assert!(StructureEvaluation::WarpBatchedFma.supports(Stage::Texture, 13_469));
        assert!(!StructureEvaluation::WarpBatchedFma.supports(Stage::Texture, 13_422));
        assert!(!StructureEvaluation::WarpBatchedFma.supports(Stage::Shape512, 3280));
        assert!(!StructureEvaluation::WarpPackedFma.supports(Stage::Texture, 13_422));
        assert!(!StructureEvaluation::WarpPackedFma.supports(Stage::Shape512, 3280));
        assert!(!StructureEvaluation::WarpCachedFma.supports(Stage::Shape1024, 13_422));
        assert!(!StructureEvaluation::WarpCachedFma.supports(Stage::Shape512, 3280));
        assert!(StructureEvaluation::WarpFixed.supports(Stage::Shape1024, 13_469));
        assert!(StructureEvaluation::WarpFixed.supports(Stage::Texture, 13_469));
        assert!(!StructureEvaluation::WarpFixed.supports(Stage::Shape512, 3280));
        assert!(StructureEvaluation::WarpPadded.supports(Stage::Shape1024, 13_469));
        assert!(StructureEvaluation::WarpPadded.supports(Stage::Texture, 13_469));
        assert!(!StructureEvaluation::WarpPadded.supports(Stage::Structure, 4096));
        assert!(!StructureEvaluation::WarpPadded.supports(Stage::Shape512, 3280));
        assert!(StructureEvaluation::WarpStream.supports(Stage::Shape1024, 13_469));
        assert!(StructureEvaluation::WarpStream.supports(Stage::Texture, 13_469));
        assert!(!StructureEvaluation::WarpStream.supports(Stage::Shape512, 3280));
        assert!(!StructureEvaluation::WarpStream.supports(Stage::Structure, 4096));
        assert!(!StructureEvaluation::WarpStream.supports(Stage::Shape1024, 13_422));
        assert!(StructureEvaluation::WarpEuler.supports(Stage::Structure, 4096));
        assert!(StructureEvaluation::WarpEuler.supports(Stage::Shape512, 3280));
        assert!(!StructureEvaluation::WarpMlp.supports(Stage::Shape512, 3280));
    }
}
