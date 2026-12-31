use crate::asset::Asset;
use crate::asset::SourceImage;
use crate::cli::output::CliOutput;
use crate::model::kandinsky::views::SixViews;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Render six orthographic views with the native CPU rasterizer.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyRenderArgs {
    /// Source RGBA PNG with transparent background.
    #[facet(args::named)]
    pub image: String,
    /// Geometry GLB to render.
    #[facet(args::named)]
    pub glb: String,
    /// New directory for the tensor bundle, aligned PNG and report.
    #[facet(args::named)]
    pub output: String,
    /// Optional existing reference views to compare.
    #[facet(args::named)]
    pub compare: Option<String>,
}
impl ModelKandinskyRenderArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let image = SourceImage::open(Path::new(&self.image), cancel)?;
        let asset = Asset::open(Path::new(&self.glb), cancel)?;
        let views = SixViews::render(&image, &asset, |_| {}, cancel)?;
        let result = views.save(
            Path::new(&self.output),
            self.compare.as_deref().map(Path::new),
            cancel,
        )?;
        Ok(CliOutput::facet(result))
    }
}
