use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Reduce a decoded detail surface to a geometry GLB.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyFinishArgs {
    /// Output directory of kandinsky-decode --stage detail --surface.
    #[facet(args::named)]
    pub surface: String,
    /// New directory for indexed tensors and geometry.glb.
    #[facet(args::named)]
    pub output: String,
    /// Target triangle count, from 1,000 to 1,500,000. Defaults to 600,000.
    #[facet(args::named)]
    pub triangles: Option<u32>,
    /// Hash intermediate reduction rounds for numerical comparison.
    #[facet(args::named, default)]
    pub trace: bool,
    /// Save one accepted round's indexed mesh for comparison (1 to 512). Also enables hashes.
    #[facet(args::named)]
    pub capture_round: Option<u32>,
}
impl ModelKandinskyFinishArgs {
    #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        use crate::model::native::kandinsky::FinishRequest;
        use crate::model::native::kandinsky::finish;
        use crate::sdk::Client;
        use std::path::Path;
        let request = FinishRequest {
            surface: Path::new(&self.surface),
            output: Path::new(&self.output),
            triangles: self.triangles.unwrap_or(600_000),
            trace: self.trace,
            capture_round: self.capture_round,
        };
        let result = finish(
            &Client::local()?,
            &request,
            |p| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,"Kandinsky3D finish"),
            cancel,
        )?;
        Ok(CliOutput::facet(result))
    }
    #[cfg(not(all(feature = "native-encoder", mesh_cuda_warp)))]
    pub(crate) fn invoke(self, _: &CancellationScope) -> Result<CliOutput> {
        drop(self);
        eyre::bail!(
            "Use teamy-mesh-native model kandinsky-finish built with native-encoder and TEAMY_MESH_BUILD_WARP=1"
        );
    }
}
