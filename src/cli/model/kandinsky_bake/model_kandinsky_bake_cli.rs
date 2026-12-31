use crate::cli::output::CliOutput;
use crate::model::kandinsky::bake::BakeRequest;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Bake the six orthographic views into two embedded PBR maps.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyBakeArgs {
    /// Point, face and UV bundle from kandinsky-unwrap.
    #[facet(args::named)]
    pub layout: String,
    /// Six-view camera bundle from kandinsky-render.
    #[facet(args::named)]
    pub views: String,
    /// Decoded albedo and material sheets from kandinsky-texture.
    #[facet(args::named)]
    pub maps: String,
    /// New directory for model.glb and bake.json.
    #[facet(args::named)]
    pub output: String,
    /// Optional reference UV raster and baked images.
    #[facet(args::named)]
    pub compare: Option<String>,
}
impl ModelKandinskyBakeArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let request = BakeRequest {
            layout: Path::new(&self.layout),
            views: Path::new(&self.views),
            maps: Path::new(&self.maps),
            output: Path::new(&self.output),
            compare: self.compare.as_deref().map(Path::new),
        };
        Ok(CliOutput::facet(request.bake(|_| {}, cancel)?))
    }
}
