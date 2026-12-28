use crate::asset::Asset;
use crate::asset::encode_png;
use crate::cli::camera_args::CameraArgs;
use crate::cli::output::CliOutput;
use crate::file_io::write_new;
use crate::preview::Camera;
use crate::preview::Volume;
use crate::preview::render;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Render one GLB, occupancy grid or job volume on CPU. Existing files are preserved.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct PreviewArgs {
    /// Source textured GLB.
    #[facet(args::named)]
    pub glb: Option<String>,
    /// Decoded binary 32³ or 64³ occupancy grid.
    #[facet(args::named)]
    pub volume: Option<String>,
    /// Latest verified native occupancy grid of this local job.
    #[facet(args::named)]
    pub job: Option<String>,
    /// New PNG path.
    #[facet(args::named)]
    pub output: String,
    /// Pixels across. Default 768.
    #[facet(args::named)]
    pub width: Option<u32>,
    /// Pixels high. Default 768.
    #[facet(args::named)]
    pub height: Option<u32>,
    /// View and shading.
    #[facet(flatten, default)]
    pub view: CameraArgs,
}
impl PreviewArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let camera = self.view.update(Camera::default())?;
        let size = [self.width.unwrap_or(768), self.height.unwrap_or(768)];
        let img = match (&self.glb, &self.volume, &self.job) {
            (Some(path), None, None) => {
                let asset = Asset::open(Path::new(path), cancel)?;
                asset.inspect(cancel)?;
                render(&asset, camera, size, cancel)?
            }
            (None, Some(path), None) => {
                Volume::open(Path::new(path), cancel)?.render(camera, size, cancel)?
            }
            (None, None, Some(id)) => Client::local()?
                .volume(&id.parse()?, cancel)?
                .render(camera, size, cancel)?,
            _ => return Err(eyre::eyre!("Choose one of --glb, --volume or --job")),
        };
        let path = write_new(Path::new(&self.output), &encode_png(&img)?, cancel)?;
        Ok(CliOutput::facet(path))
    }
}
