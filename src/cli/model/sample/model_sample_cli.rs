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
    /// Requires a fresh, complete Turbo structure CUDA pass with seed 42.
    #[facet(args::named)]
    pub operators: Option<String>,
    /// For --operators with bf16 only. cuda-clock moves timestep features
    /// to CUDA. paired additionally batches negative and image branches.
    /// full-attention also evaluates all query rows in a fused CUDA operation.
    #[facet(args::named)]
    pub evaluation: Option<StructureEvaluation>,
    /// Test key tiling at the first self-attention call on verified inputs.
    /// Requires full-attention with complete operator digests. The trajectory is unchanged.
    #[facet(args::named, default)]
    pub attention_study: bool,
    /// Native encoder .f32 file. Use 512 for structure and shape512, 1024 otherwise.
    #[facet(args::named)]
    pub conditioning: String,
    /// Binary mask for sparse passes. 32³ for shape512, 64³ for shape1024 and texture.
    #[facet(args::named)]
    pub occupancy: Option<String>,
    /// The final 1024 shape .f32 checkpoint, for the texture pass only.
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
        if self.cuda {
            let observe = |p: &Progress| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Native CUDA");
            return Ok(CliOutput::facet(sample_cuda(
                &Client::local()?,
                &req,
                self.operators.as_deref().map(Path::new),
                self.evaluation,
                self.attention_study,
                observe,
                cancel,
            )?));
        }
        eyre::ensure!(self.operators.is_none(), "--operators requires --cuda");
        eyre::ensure!(self.evaluation.is_none(), "--evaluation requires --cuda");
        eyre::ensure!(!self.attention_study, "--attention-study requires --cuda");
        require_cpu()?;
        let job = Sampling::prepare(&req, cancel)?;
        let observe = |p: &Progress| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Native CPU");
        let flow = Flow::load(&Client::local()?, req.stage, req.variant, observe, cancel)?;
        Ok(CliOutput::facet(flow.sample(job, observe, cancel)?))
    }
}
