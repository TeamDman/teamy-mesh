use crate::cli::output::CliOutput;
use crate::model::kandinsky::Flow;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Decode geometry latents into the complete coarse or detail occupancy grid.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent Figue switches select diagnostic checkpoints"
)]
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyDecodeArgs {
    /// The coarse 7,471-token or detail 32,768-token VAE.
    #[facet(args::named)]
    pub stage: Flow,
    /// Latent tensor directory from a completed kandinsky-sample run.
    #[facet(args::named)]
    pub latents: String,
    /// Directory containing anchors.bin and anchors.json. Required for detail.
    #[facet(args::named)]
    pub anchors: Option<String>,
    /// New destination for decoded tensors.
    #[facet(args::named)]
    pub output: String,
    /// Evaluate all eight sparse attention blocks and first learned refinement.
    #[facet(args::named, default)]
    pub sparse: bool,
    /// Evaluate the first one, two or all three learned upsampling levels.
    #[facet(args::named)]
    pub levels: Option<u8>,
    /// Evaluate the entire implicit field. Implies all three refinement levels.
    #[facet(args::named, default)]
    pub field: bool,
    /// Extract the indexed raw surface before repair. Implies the entire field.
    #[facet(args::named, default)]
    pub surface: bool,
    /// Include image-derived activation samples.
    #[facet(args::named, default)]
    pub trace: bool,
    /// Directory of matching synthetic reference measurements.
    #[facet(args::named)]
    pub compare: Option<String>,
}
impl ModelKandinskyDecodeArgs {
    #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        use crate::model::native::kandinsky::DecoderRequest;
        use crate::model::native::kandinsky::decode;
        use crate::sdk::Client;
        use std::path::Path;
        let request = DecoderRequest {
            stage: self.stage,
            levels: self.levels.or(if self.field || self.surface {
                Some(3)
            } else {
                self.sparse.then_some(0)
            }),
            field: self.field || self.surface,
            surface: self.surface,
            latents: Path::new(&self.latents),
            anchors: self.anchors.as_deref().map(Path::new),
            output: Path::new(&self.output),
            trace: self.trace,
            compare: self.compare.as_deref().map(Path::new),
        };
        let result = decode(
            &Client::local()?,
            &request,
            |p| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Kandinsky3D decoding"),
            cancel,
        )?;
        Ok(CliOutput::facet(result))
    }
    #[cfg(not(all(feature = "native-encoder", mesh_cuda_warp)))]
    pub(crate) fn invoke(self, _: &CancellationScope) -> Result<CliOutput> {
        drop(self);
        eyre::bail!(
            "Use teamy-mesh-native model kandinsky-decode built with native-encoder and TEAMY_MESH_BUILD_WARP=1"
        );
    }
}
