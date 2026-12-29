use crate::cli::output::CliOutput;
use crate::model::Precision;
use crate::model::Stage;
use crate::model::StructureEvaluation;
use crate::sdk::Variant;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Run a single cached flow network with verified, resumable Euler checkpoints.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelSampleArgs {
    /// One of structure (default), shape512, shape1024 or texture.
    #[facet(args::named)]
    pub stage: Option<Stage>,
    /// Turbo (default) or stock.
    #[facet(args::named)]
    pub variant: Option<Variant>,
    /// Base seed. The texture pass advances it once.
    #[facet(args::named)]
    pub seed: Option<u32>,
    /// f32 (default) or bf16 projections. Euler arithmetic and saved latents stay f32.
    #[facet(args::named)]
    pub precision: Option<Precision>,
    /// Explicitly run the Turbo transformer on GPU 0. Requires the guarded CUDA environment.
    #[facet(args::named, default)]
    pub cuda: bool,
    /// Compare synthetic operator samples against a verified model trace folder.
    /// Requires a fresh, complete Turbo structure or streamed CUDA pass with seed 42.
    #[facet(args::named)]
    pub operators: Option<String>,
    /// For --operators with bf16. cuda-clock moves timestep features
    /// to CUDA. paired additionally batches negative and image branches.
    /// full-attention also evaluates all query rows in a fused CUDA operation.
    /// warp uses the optional embedded `sm_89` kernel over the paired branches.
    /// warp-mlp also leaves the full structure MLP in a single batch.
    /// warp-euler additionally uses tensor Euler updates and guidance on CUDA.
    /// For shape512, warp-euler requires the pinned caddy image features
    /// and 32-cubed reference mask. Omit --operators for that pass.
    /// warp-spatial additionally builds sparse rotary phases on CUDA.
    /// warp-frequency also moves sparse inverse frequencies to CUDA.
    /// warp-stream runs the isolated high-resolution caddy with CPU-staged
    /// activations and up to 8,192 rows per CUDA page, including on resume.
    /// warp-padded pads the final row-independent MLP to the full page size.
    /// warp-fixed also pads the final independent velocity projection.
    /// warp-euler-fma, warp-spatial-fma and warp-fixed-fma explicitly fuse
    /// polynomial operations in the CPU Gaussian transform at the same seed.
    /// warp-cached-fma retains the same two projected pages on CUDA during
    /// self-attention. Only the pinned high-resolution caddy controls use it.
    /// warp-device-fma also keeps the separate residual pages on CUDA
    /// between blocks. warp-packed-fma adds a paired K/V memory layout
    /// for the same synthetic experiment. warp-batched-fma also dispatches
    /// up to eight independently guarded query pages together. The key
    /// bounds and allocator cap stay the same.
    /// With --operators, a first MLP or output mismatch on identical input measures
    /// 18 fixed page sizes separately, without changing the trajectory.
    #[facet(args::named)]
    pub evaluation: Option<StructureEvaluation>,
    /// Test key tiling at the first self-attention call on verified inputs.
    /// Requires full-attention with complete operator digests. The trajectory is unchanged.
    #[facet(args::named, default)]
    pub attention_study: bool,
    /// Compare an optional `sm_89` device kernel with the same verified inputs.
    /// Requires full-attention and a worker built with `TEAMY_MESH_BUILD_WARP=1`.
    #[facet(args::named, default)]
    pub warp_study: bool,
    /// Native encoder .f32 file. Use 512 for structure and shape512, 1024 otherwise.
    #[facet(args::named)]
    pub conditioning: String,
    /// Binary mask for sparse passes. 32³ for shape512, 64³ for shape1024 and texture.
    #[facet(args::named)]
    pub occupancy: Option<String>,
    /// The final 1024 shape .f32 checkpoint, for the texture pass only.
    /// Streamed controls accept a matching terminal shape with its adjacent
    /// .json descriptor, or the original isolated synthetic latent.
    #[facet(args::named)]
    pub shape: Option<String>,
    /// Directory for step-NN.f32 tensors and step-NN.json descriptors. Never overwrites.
    #[facet(args::named)]
    pub output: String,
    /// Last step to complete, starting at 1. The schedule is unchanged.
    #[facet(args::named)]
    pub until: Option<usize>,
    /// Previous step-NN.json with a matching adjacent tensor.
    #[facet(args::named)]
    pub resume: Option<String>,
}
impl ModelSampleArgs {
    #[cfg(not(feature = "native-encoder"))]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let _ = self;
        eyre::bail!(
            "Use teamy-mesh-native with feature native-encoder and LibTorch 2.11.0. See scripts/Use-MeshTorch.ps1."
        );
    }
    #[cfg(feature = "native-encoder")]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        use crate::model::native::AttentionStudy;
        use crate::model::native::Flow;
        use crate::model::native::SampleRequest;
        use crate::model::native::Sampling;
        use crate::model::native::require_cpu;
        use crate::model::native::sample_cuda;
        use crate::sdk::Client;
        use crate::sdk::Progress;
        use std::path::Path;
        tch::set_num_threads(1);
        let req = SampleRequest {
            stage: self.stage.unwrap_or(Stage::Structure),
            variant: self.variant.unwrap_or_default(),
            seed: self.seed.unwrap_or(42),
            precision: self.precision.unwrap_or_default(),
            conditioning: self.conditioning.into(),
            occupancy: self.occupancy.map(Into::into),
            shape: self.shape.map(Into::into),
            output: self.output.into(),
            until: self.until,
            resume: self.resume.map(Into::into),
        };
        eyre::ensure!(
            !(self.attention_study && self.warp_study),
            "Choose one attention study"
        );
        let study = if self.warp_study {
            AttentionStudy::Warp
        } else if self.attention_study {
            AttentionStudy::Online
        } else {
            AttentionStudy::Off
        };
        if self.cuda {
            let observe = |p: &Progress| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Native CUDA");
            return Ok(CliOutput::facet(sample_cuda(
                &Client::local()?,
                &req,
                self.operators.as_deref().map(Path::new),
                self.evaluation,
                study,
                observe,
                cancel,
            )?));
        }
        eyre::ensure!(self.operators.is_none(), "--operators requires --cuda");
        eyre::ensure!(self.evaluation.is_none(), "--evaluation requires --cuda");
        eyre::ensure!(!self.attention_study, "--attention-study requires --cuda");
        eyre::ensure!(!self.warp_study, "--warp-study requires --cuda");
        require_cpu()?;
        let job = Sampling::prepare(&req, cancel)?;
        let observe = |p: &Progress| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Native CPU");
        let flow = Flow::load(&Client::local()?, req.stage, req.variant, observe, cancel)?;
        Ok(CliOutput::facet(flow.sample(job, observe, cancel)?))
    }
}
