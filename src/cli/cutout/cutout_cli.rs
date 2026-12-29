use crate::asset::ColorKey;
use crate::asset::Corner;
use crate::asset::Cutout;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Remove a solid background connected to the edges of a local PNG.
/// Preview the counts first or save a new transparent generation input.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct CutoutArgs {
    /// PNG with a solid background, 2 to 4096 pixels per side.
    #[facet(args::named)]
    pub image: String,
    /// Sample top-left (default), top-right, bottom-left or bottom-right.
    #[facet(args::named)]
    pub corner: Option<Corner>,
    /// Maximum RGB channel distance to remove. Default 12.
    #[facet(args::named)]
    pub tolerance: Option<u8>,
    /// Additional transition width. Default 16. Tolerance plus feather must fit 255.
    #[facet(args::named)]
    pub feather: Option<u8>,
    /// New .png file. Omitting it leaves all files unchanged.
    #[facet(args::named)]
    pub output: Option<String>,
}
impl CutoutArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let defaults = ColorKey::default();
        let settings = ColorKey {
            corner: self.corner.unwrap_or(defaults.corner),
            tolerance: self.tolerance.unwrap_or(defaults.tolerance),
            feather: self.feather.unwrap_or(defaults.feather),
        };
        let preview = Cutout::open(Path::new(&self.image), settings, cancel)?;
        let report = if let Some(output) = self.output {
            preview.save(Path::new(&output), cancel)?
        } else {
            preview.report().clone()
        };
        Ok(CliOutput::facet(report))
    }
}
