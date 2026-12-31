use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Compute both geometry image conditions with the native pinned ViT-H+.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyEncodeArgs {
    /// Transparent input PNG.
    #[facet(args::named)]
    pub image: String,
    /// Select guarded CUDA with BF16 projections. CPU runs FP32.
    #[facet(args::named, default)]
    pub cuda: bool,
    /// New directory for raw little-endian strings of f32 image features, positions and CLS.
    #[facet(args::named)]
    pub output: Option<String>,
    /// Include pixels, embeddings and intermediate block outputs in the new directory.
    #[facet(args::named, default)]
    pub trace: bool,
    /// Root of a matching synthetic oracle trace. Verify all shapes and digests.
    #[facet(args::named)]
    pub compare: Option<String>,
}
impl ModelKandinskyEncodeArgs {
    #[cfg(feature = "native-encoder")]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        use crate::model::native::kandinsky::EncodeRequest;
        use crate::model::native::kandinsky::encode;
        use crate::sdk::Client;
        use std::path::Path;
        let request = EncodeRequest {
            image: Path::new(&self.image),
            cuda: self.cuda,
            output: self.output.as_deref().map(Path::new),
            compare: self.compare.as_deref().map(Path::new),
            trace: self.trace,
        };
        let report = encode(
            &Client::local()?,
            &request,
            |p| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Kandinsky3D encoder"),
            cancel,
        )?;
        Ok(CliOutput::facet(report))
    }
    #[cfg(not(feature = "native-encoder"))]
    pub(crate) fn invoke(self, _: &CancellationScope) -> Result<CliOutput> {
        drop(self);
        eyre::bail!("Use teamy-mesh-native model kandinsky-encode with the native-encoder build");
    }
}
