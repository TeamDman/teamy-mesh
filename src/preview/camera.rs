use super::Samples;
use super::Shading;
use super::TextureFilter;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
/// Orthographic camera. Pan offsets use the smaller viewport dimension as their unit.
#[derive(Clone, Copy, Debug, PartialEq, Facet)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub pan_x: f32,
    pub pan_y: f32,
    pub shading: Shading,
    #[facet(default)]
    pub texture_filter: TextureFilter,
    #[facet(default)]
    pub samples: Samples,
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 18.,
            pitch: 14.,
            zoom: 1.,
            pan_x: 0.,
            pan_y: 0.,
            shading: Shading::Studio,
            texture_filter: TextureFilter::Nearest,
            samples: Samples::One,
        }
    }
}
impl Camera {
    /// Shared studio drag sensitivity, in logical points.
    #[cfg(feature = "desktop")]
    pub(crate) fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw = (self.yaw - dx * 0.48).rem_euclid(360.);
        self.pitch = (self.pitch + dy * 0.42).clamp(-90., 90.);
    }

    /// # Errors
    /// Rejects nonfinite parameters and values outside the navigation limits.
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.yaw.is_finite() && (-90.0..=90.0).contains(&self.pitch),
            "Provide a finite orbit angle and elevation between -90 and 90"
        );
        ensure!(
            (0.05..=32.0).contains(&self.zoom),
            "Zoom must be between 0.05 and 32"
        );
        ensure!(
            self.pan_x.is_finite() && self.pan_y.is_finite(),
            "Pan must be finite"
        );
        Ok(Self {
            yaw: self.yaw.rem_euclid(360.),
            ..self
        })
    }
}
