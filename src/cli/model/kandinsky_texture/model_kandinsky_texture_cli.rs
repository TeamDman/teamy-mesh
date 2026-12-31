use crate::cli::output::CliOutput;
use crate::model::kandinsky::TexturePhase;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Run one guarded BF16 texture stage. Inputs and outputs are local bundles.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyTextureArgs {
    /// Encode views, sample texture latents or decode a completed diffusion trajectory.
    #[facet(args::named)]
    pub phase: TexturePhase,
    /// Completed render or diffusion directory.
    #[facet(args::named)]
    pub input: String,
    /// New destination directory.
    #[facet(args::named)]
    pub output: String,
    /// Seed for the posterior and independent diffusion streams. Defaults to 42.
    #[facet(args::named)]
    pub seed: Option<u32>,
    /// Stop after an exact update in the 20-step sampling schedule.
    #[facet(args::named)]
    pub until: Option<u16>,
    /// Restart sampling from a compatible step-NN checkpoint.
    #[facet(args::named)]
    pub resume: Option<String>,
    /// Retain detailed checkpoints in the output directory.
    #[facet(args::named, default)]
    pub trace: bool,
    /// Optional directory of matching reference tensors.
    #[facet(args::named)]
    pub compare: Option<String>,
}
impl ModelKandinskyTextureArgs {
    #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        use crate::model::native::kandinsky::TextureRequest;
        use crate::model::native::kandinsky::texture;
        use crate::sdk::Client;
        use std::path::Path;
        let request = TextureRequest {
            phase: self.phase,
            input: Path::new(&self.input),
            output: Path::new(&self.output),
            seed: self.seed.unwrap_or(42),
            until: self.until,
            resume: self.resume.as_deref().map(Path::new),
            trace: self.trace,
            compare: self.compare.as_deref().map(Path::new),
        };
        let report = texture(
            &Client::local()?,
            &request,
            |p| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Kandinsky3D texture"),
            cancel,
        )?;
        Ok(CliOutput::facet(report))
    }
    #[cfg(not(all(feature = "native-encoder", mesh_cuda_warp)))]
    pub(crate) fn invoke(self, _: &CancellationScope) -> Result<CliOutput> {
        drop(self);
        eyre::bail!(
            "Use teamy-mesh-native model kandinsky-texture built with native-encoder and TEAMY_MESH_BUILD_WARP=1"
        );
    }
}
