use crate::studio::Resource;
use crate::window::Geometry;
use crate::window::Launch;
use arbitrary::Arbitrary;
use facet::Facet;
use figue as args;

/// Studio launch settings.
#[derive(Facet, Arbitrary, Debug, PartialEq, Default)]
#[facet(rename_all = "kebab-case")]
pub struct LaunchArgs {
    /// Run an independent software window without taking focus.
    #[facet(args::named, default)]
    pub headless: bool,
    /// Open the existing synthetic tea caddy and its verified Turbo Hybrid revision.
    #[facet(args::named, default)]
    pub demo: bool,
    /// Transparent PNG input.
    #[facet(args::named)]
    pub image: Option<String>,
    /// Textured GLB to inspect.
    #[facet(args::named)]
    pub glb: Option<String>,
    /// Local 32³ or 64³ occupancy mask to inspect on the Volume page.
    #[facet(args::named)]
    pub volume: Option<String>,
    /// Parent folder for new revisions.
    #[facet(args::named)]
    pub output: Option<String>,
    /// Logical viewport width, default 1320.
    #[facet(args::named)]
    pub width: Option<u32>,
    /// Logical viewport height, default 840.
    #[facet(args::named)]
    pub height: Option<u32>,
    /// Headless pixels per logical point, default 1. Native windows follow display DPI.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub scale: Option<f32>,
}
impl LaunchArgs {
    pub(crate) fn launch(self, isolated: bool) -> eyre::Result<Launch> {
        let geometry = Geometry {
            width: self.width.unwrap_or(1320),
            height: self.height.unwrap_or(840),
            scale: self.scale.unwrap_or(1.),
        }
        .validate()?;
        eyre::ensure!(
            self.headless || (geometry.scale - 1.).abs() < f32::EPSILON,
            "Native scale follows the display"
        );
        eyre::ensure!(
            !self.demo || (self.image.is_none() && self.glb.is_none() && self.volume.is_none()),
            "Use --demo or explicit input files"
        );
        let resource = Resource::files(
            self.image.map(Into::into),
            self.glb.map(Into::into),
            self.volume.map(Into::into),
        )?;
        Ok(Launch {
            headless: self.headless,
            isolated,
            geometry,
            resource,
            output: self.output.map(Into::into),
            demo: self.demo,
        })
    }
}
