use crate::asset::SourceImage;
use crate::cli::output::CliOutput;
use crate::model::kandinsky::Inputs;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Prepare both image conditions using native Rust. No GPU, model or worker required.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelKandinskyPrepareArgs {
    /// Source RGBA PNG with transparent background.
    #[facet(args::named)]
    pub image: String,
    /// Save a new 1024-square RGB canvas preview composited on white.
    #[facet(args::named)]
    pub output: Option<String>,
}
impl ModelKandinskyPrepareArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let image = SourceImage::open(Path::new(&self.image), cancel)?;
        let inputs = Inputs::prepare(&image, cancel)?;
        if let Some(path) = self.output {
            inputs.canvas.save_preview(Path::new(&path), cancel)?;
        }
        Ok(CliOutput::facet(inputs.report))
    }
}
