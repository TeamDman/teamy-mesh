use crate::cli::output::CliOutput;
use crate::model::DecodeTarget;
use crate::model::Precision;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Run a sparse VAE pass on CPU or CUDA and save typed arrays with their receipt.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelDecodeArgs {
    /// Cascade produces occupancy-64.u8. Surface produces geometry and a subdivision guide.
    /// Texture uses that guide to decode materials in the exact vertex order.
    #[facet(args::named)]
    pub target: DecodeTarget,
    /// Binary occupancy grid. Use 32³ for cascade and 64³ otherwise.
    #[facet(args::named)]
    pub occupancy: String,
    /// Final step-NN.f32 for shape512, shape1024 or texture respectively.
    #[facet(args::named)]
    pub latent: String,
    /// Surface subdivisions.bin, for texture only.
    #[facet(args::named)]
    pub guide: Option<String>,
    /// Empty destination for this pass. Existing files are preserved.
    #[facet(args::named)]
    pub output: String,
    /// f32 (default) or bf16.
    #[facet(args::named)]
    pub precision: Option<Precision>,
    /// Explicit RTX 4090 decoder qualification, f32 only. Requires the guarded CUDA environment.
    #[facet(args::named, default)]
    pub cuda: bool,
}
impl ModelDecodeArgs {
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
        use crate::model::native::DecodeRequest;
        use crate::model::native::SparseDecoder;
        use crate::model::native::require_cpu;
        use crate::sdk::Client;
        use crate::sdk::Progress;
        use eyre::ensure;
        if !self.cuda {
            require_cpu()?;
        }
        tch::set_num_threads(1);
        ensure!(
            (self.target == DecodeTarget::Texture) == self.guide.is_some(),
            "Supply --guide only and always for texture"
        );
        let request = DecodeRequest {
            target: self.target,
            precision: self.precision.unwrap_or_default(),
            occupancy: self.occupancy.into(),
            latent: self.latent.into(),
            guide: self.guide.map(Into::into),
            output: self.output.into(),
        };
        let observe = |p: &Progress| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Native decoder");
        let client = Client::local()?;
        let report = if self.cuda {
            SparseDecoder::run_cuda_once(&client, &request, observe, cancel)?
        } else {
            SparseDecoder::run_once(&client, &request, observe, cancel)?
        };
        Ok(CliOutput::facet(report))
    }
}
