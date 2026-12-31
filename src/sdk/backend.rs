use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Default, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Backend {
    #[default]
    Reference,
    NativeCpu,
    NativeCuda,
    Inspect,
    /// All nine neural passes use the guarded GPU. Preparation, RNG,
    /// scheduling, sparse indexing and GLB publication stay on CPU.
    NativeCudaFull,
    /// Nine passes. CUDA `DINOv3` rotary phases, BF16 flow projections and
    /// attention, float32 decoders with host staging, native CPU export.
    NativeCudaBf16,
    /// BF16 sampler and BF16 sparse VAE. Dense structure remains float32.
    NativeCudaBf16Vae,
    /// BF16 VAE with one guarded CUDA context per job and paired key/value pages.
    NativeCudaSession,
    /// Native two-stage geometry using the Kandinsky model.
    NativeKandinsky,
}
impl Backend {
    #[must_use]
    pub const fn generates(self) -> bool {
        matches!(self, Self::Reference) || self.native()
    }

    #[must_use]
    pub const fn native(self) -> bool {
        matches!(self, Self::NativeCpu) || self.cuda()
    }

    /// Nine guarded native stages including the encoder and dense decoder.
    #[must_use]
    pub const fn full_cuda(self) -> bool {
        matches!(self, Self::NativeCudaFull) || self.bf16_sampler()
    }

    #[must_use]
    pub const fn bf16_sampler(self) -> bool {
        matches!(self, Self::NativeCudaBf16) || self.bf16_vae()
    }

    #[must_use]
    pub const fn bf16_vae(self) -> bool {
        matches!(self, Self::NativeCudaBf16Vae | Self::NativeCudaSession)
    }

    /// Includes the seven-pass and nine-pass native modes.
    #[must_use]
    pub const fn cuda(self) -> bool {
        matches!(self, Self::NativeCuda | Self::NativeKandinsky) || self.full_cuda()
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::NativeCpu => "native-cpu",
            Self::NativeCuda => "native-cuda",
            Self::NativeCudaFull => "native-cuda-full",
            Self::NativeCudaBf16 => "native-cuda-bf16",
            Self::NativeCudaBf16Vae => "native-cuda-bf16-vae",
            Self::NativeCudaSession => "native-cuda-session",
            Self::NativeKandinsky => "native-kandinsky",
            Self::Inspect => "inspect",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cuda_modes_remain_distinct_in_cli_and_json() -> eyre::Result<()> {
        for backend in [
            Backend::NativeCuda,
            Backend::NativeCudaFull,
            Backend::NativeCudaBf16,
            Backend::NativeCudaBf16Vae,
            Backend::NativeCudaSession,
        ] {
            let json = format!("\"{}\"", backend.name());
            assert_eq!(facet_json::to_string(&backend)?, json);
            assert_eq!(facet_json::from_str::<Backend>(&json)?, backend);
            assert!(backend.cuda() && backend.native() && backend.generates());
            assert_eq!(backend.full_cuda(), backend != Backend::NativeCuda);
            assert_eq!(
                backend.bf16_vae(),
                matches!(
                    backend,
                    Backend::NativeCudaBf16Vae | Backend::NativeCudaSession
                )
            );
            assert_eq!(
                backend.bf16_sampler(),
                backend.name().contains("bf16") || backend == Backend::NativeCudaSession
            );
        }
        Ok(())
    }
}
