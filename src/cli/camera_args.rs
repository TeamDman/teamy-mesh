use crate::preview::Camera;
use crate::preview::Samples;
use crate::preview::Shading;
use crate::preview::TextureFilter;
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
    /// GLB texture sampling. Defaults to nearest for reproducible inspection.
    #[facet(args::named)]
    pub texture_filter: Option<TextureFilter>,
    /// Samples per pixel. Choose one (default) or four for antialiased edges.
    #[facet(args::named)]
    pub samples: Option<Samples>,
}
impl CameraArgs {
    pub(crate) fn update(&self, c: Camera) -> eyre::Result<Camera> {
        let c = if self.fit {
            Camera {
                shading: c.shading,
                texture_filter: c.texture_filter,
                samples: c.samples,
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
            texture_filter: self.texture_filter.unwrap_or(c.texture_filter),
            samples: self.samples.unwrap_or(c.samples),
        }
        .validate()
    }
}
