use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Normalize and voxelize a coarse surface for the detail transformer.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyAnchorsArgs {
    /// Output directory of kandinsky-decode --stage coarse --surface.
    #[facet(args::named)]
    pub surface: String,
    /// New directory for anchors, shift and scale.
    #[facet(args::named)]
    pub output: String,
    /// Independent surface sampling seed. Defaults to 42.
    #[facet(args::named)]
    pub seed: Option<u32>,
    /// Matching synthetic reference measurements.
    #[facet(args::named)]
    pub compare: Option<String>,
}
impl ModelKandinskyAnchorsArgs {
    #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        use crate::model::native::kandinsky::AnchorRequest;
        use crate::model::native::kandinsky::anchors;
        use crate::sdk::Client;
        use std::path::Path;
        let request = AnchorRequest {
            surface: Path::new(&self.surface),
            output: Path::new(&self.output),
            seed: self.seed.unwrap_or(42),
            compare: self.compare.as_deref().map(Path::new),
        };
        let result = anchors(
            &Client::local()?,
            &request,
            |p| tracing::info!(phase=%p.phase,"Kandinsky3D anchors"),
            cancel,
        )?;
        Ok(CliOutput::facet(result))
    }
    #[cfg(not(all(feature = "native-encoder", mesh_cuda_warp)))]
    pub(crate) fn invoke(self, _: &CancellationScope) -> Result<CliOutput> {
        drop(self);
        eyre::bail!(
            "Use teamy-mesh-native model kandinsky-anchors built with native-encoder and TEAMY_MESH_BUILD_WARP=1"
        );
    }
}
