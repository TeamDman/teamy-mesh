use eyre::Result;
use eyre::ensure;
use facet::Facet;
#[derive(Debug, Clone, Copy, PartialEq, Facet)]
pub struct Geometry {
    pub width: u32,
    pub height: u32,
    pub scale: f32,
}
impl Default for Geometry {
    fn default() -> Self {
        Self {
            width: 1320,
            height: 840,
            scale: 1.,
        }
    }
}
impl Geometry {
    /// # Errors
    /// Rejects unsupported scale or capture sizes before allocating a frame.
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.width >= 480 && self.height >= 360,
            "Use at least 480 by 360 logical points"
        );
        ensure!(
            self.scale.is_finite() && (0.5..=4.).contains(&self.scale),
            "Use a scale between 0.5 and 4"
        );
        let w = f64::from(self.width) * f64::from(self.scale);
        let h = f64::from(self.height) * f64::from(self.scale);
        ensure!(
            w.round() * h.round() <= 32_000_000. && w <= 65535. && h <= 65535.,
            "Capture exceeds the 32 megapixel frame budget"
        );
        Ok(self)
    }
}
