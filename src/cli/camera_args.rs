use crate::preview::Camera;
use crate::preview::Shading;
use arbitrary::Arbitrary;
use facet::Facet;
use figue as args;

/// Camera settings.
#[derive(Facet, Arbitrary, Debug, PartialEq, Default)]
#[facet(rename_all = "kebab-case")]
pub struct CameraArgs {
    /// Reset orbit, zoom and pan before applying explicit overrides.
    #[facet(args::named, default)]
    pub fit: bool,
    /// Orbit in degrees. Default 18.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub yaw: Option<f32>,
    /// Elevation from -90 to 90 degrees. Default 14.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub pitch: Option<f32>,
    /// Zoom factor. Default 1.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub zoom: Option<f32>,
    /// Horizontal pan as a fraction of the shorter viewport edge.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub pan_x: Option<f32>,
    /// Vertical pan as a fraction of the shorter viewport edge.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub pan_y: Option<f32>,
    /// Lighting and material mode. Default studio.
    #[facet(args::named)]
    pub shading: Option<Shading>,
}
impl CameraArgs {
    pub(crate) fn update(&self, c: Camera) -> eyre::Result<Camera> {
        let c = if self.fit {
            Camera {
                shading: c.shading,
                ..Camera::default()
            }
        } else {
            c
        };
        Camera {
            yaw: self.yaw.unwrap_or(c.yaw),
            pitch: self.pitch.unwrap_or(c.pitch),
            zoom: self.zoom.unwrap_or(c.zoom),
            pan_x: self.pan_x.unwrap_or(c.pan_x),
            pan_y: self.pan_y.unwrap_or(c.pan_y),
            shading: self.shading.unwrap_or(c.shading),
        }
        .validate()
    }
}
