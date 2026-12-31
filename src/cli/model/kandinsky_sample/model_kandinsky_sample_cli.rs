use crate::cli::output::CliOutput;
use crate::model::kandinsky::Flow;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Run the FP16 coarse or detail flow on the guarded native CUDA worker.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskySampleArgs {
    /// The coarse 7,471-token or detail 32,768-token transformer.
    #[facet(args::named)]
    pub stage: Flow,
    /// Verified features and positions from kandinsky-encode.
    #[facet(args::named)]
    pub encoding: String,
    /// Directory containing anchors.bin and anchors.json. Required for detail.
    #[facet(args::named)]
    pub anchors: Option<String>,
    /// Seed for this stage’s independent noise stream. Defaults to 42.
    #[facet(args::named)]
    pub seed: Option<u32>,
    /// New destination for latents and restart checkpoints.
    #[facet(args::named)]
    pub output: String,
    /// Resume from a step-NN directory with the same settings and evidence.
    #[facet(args::named)]
    pub resume: Option<String>,
    /// Stop after this step without changing the schedule.
    #[facet(args::named)]
    pub until: Option<u16>,
    /// Include image-derived activation samples.
    #[facet(args::named, default)]
    pub trace: bool,
    /// Directory of matching synthetic reference measurements.
    #[facet(args::named)]
    pub compare: Option<String>,
}
impl ModelKandinskySampleArgs {
    #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        use crate::model::native::kandinsky::FlowRequest;
        use crate::model::native::kandinsky::sample;
        use crate::sdk::Client;
        use std::path::Path;
        let request = FlowRequest {
            stage: self.stage,
            encoding: Path::new(&self.encoding),
            anchors: self.anchors.as_deref().map(Path::new),
            output: Path::new(&self.output),
            resume: self.resume.as_deref().map(Path::new),
            trace: self.trace,
            until: self.until,
            compare: self.compare.as_deref().map(Path::new),
            seed: self.seed.unwrap_or(42),
        };
        let result = sample(
            &Client::local()?,
            &request,
            |p| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Kandinsky3D sampling"),
            cancel,
        )?;
        Ok(CliOutput::facet(result))
    }
    #[cfg(not(all(feature = "native-encoder", mesh_cuda_warp)))]
    pub(crate) fn invoke(self, _: &CancellationScope) -> Result<CliOutput> {
        drop(self);
        eyre::bail!(
            "Use teamy-mesh-native model kandinsky-sample built with native-encoder and TEAMY_MESH_BUILD_WARP=1"
        );
    }
}
