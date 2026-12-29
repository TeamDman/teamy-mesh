use crate::cli::output::CliOutput;
use crate::model::DecodeTarget;
use crate::model::DecoderBatch;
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
    /// Explicit RTX 4090 decoder qualification. Use --stream for a BF16 control.
    #[facet(args::named, default)]
    pub cuda: bool,
    /// Keep feature grids on the host and project bounded CUDA pages. Requires --cuda.
    #[facet(args::named, default)]
    pub stream: bool,
    /// For --cuda --stream, stage one source grid on the
    /// device when it fits the bounded read-only convolution cache.
    #[facet(args::named, default)]
    pub cache_neighbors: bool,
    /// With --cache-neighbors, compare every activation with the verified
    /// synthetic trace made by model trace --capture decoder-layers.
    #[facet(args::named)]
    pub layer_reference: Option<String>,
    /// With --layer-reference only. Use gather (512 MiB convolution tiles),
    /// wide (also 16,384-row MLP pages), fixed (pad the last MLP page)
    /// matrix (whole MLP batches bounded to 256 MiB of BF16 input) or
    /// grid (also apply complete score and output heads up to 448 MiB).
    #[facet(args::named)]
    pub batch: Option<DecoderBatch>,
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
        ensure!(!self.stream || self.cuda, "Use --stream with --cuda");
        ensure!(
            !self.cache_neighbors || self.stream,
            "Use --cache-neighbors with --cuda --stream"
        );
        ensure!(
            self.layer_reference.is_none()
                || self.cache_neighbors && self.precision == Some(Precision::Bf16),
            "Use --layer-reference with --cache-neighbors --precision bf16"
        );
        ensure!(
            self.batch.is_none() || self.layer_reference.is_some(),
            "Use --batch only with --layer-reference"
        );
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
        let report = if let Some(reference) = self.layer_reference {
            SparseDecoder::run_cuda_observed(
                &client,
                &request,
                reference.as_ref(),
                self.batch,
                observe,
                cancel,
            )?
        } else if self.cache_neighbors {
            SparseDecoder::run_cuda_cached(&client, &request, observe, cancel)?
        } else if self.stream {
            SparseDecoder::run_cuda_streamed(&client, &request, observe, cancel)?
        } else if self.cuda {
            SparseDecoder::run_cuda_once(&client, &request, observe, cancel)?
        } else {
            SparseDecoder::run_once(&client, &request, observe, cancel)?
        };
        Ok(CliOutput::facet(report))
    }
}
