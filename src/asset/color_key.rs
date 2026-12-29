use super::Corner;
use eyre::Result;
use eyre::ensure;
use facet::Facet;

/// Color distances use the maximum absolute RGB channel difference.
/// Transparency can spread only through four-connected edge pixels.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Facet)]
pub struct ColorKey {
    pub corner: Corner,
    pub tolerance: u8,
    pub feather: u8,
}

impl Default for ColorKey {
    fn default() -> Self {
        Self {
            corner: Corner::TopLeft,
            tolerance: 12,
            feather: 16,
        }
    }
}

impl ColorKey {
    /// # Errors
    /// Rejects a combined threshold beyond an eight-bit color channel.
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.tolerance.checked_add(self.feather).is_some(),
            "Tolerance plus feather must stay at or below 255"
        );
        Ok(())
    }

    /// Return the residual opacity on a path from the border. Fully
    /// transparent pixels connect regions irrespective of their hidden RGB.
    pub(super) fn opacity(self, key: [u8; 3], pixel: [u8; 4]) -> u8 {
        if pixel[3] == 0 {
            return 0;
        }
        let delta = (0..3)
            .map(|i| pixel[i].abs_diff(key[i]))
            .max()
            .unwrap_or_default();
        let left = delta.saturating_sub(self.tolerance);
        if left == 0 {
            return 0;
        }
        if left >= self.feather {
            return 255;
        }
        let span = u16::from(self.feather);
        u8::try_from((u16::from(left) * 255 + span / 2) / span).unwrap_or(255)
    }

    /// Unmix the sampled background from partially covered edges.
    pub(super) fn separate(pixel: [u8; 4], key: [u8; 3], opacity: u8) -> [u8; 4] {
        if opacity == 0 {
            return [0; 4];
        }
        let mut out = pixel;
        let weight = i32::from(opacity);
        for i in 0..3 {
            let numerator = i32::from(pixel[i]) * 255 - i32::from(key[i]) * (255 - weight);
            let value = (numerator + weight / 2) / weight;
            out[i] = u8::try_from(value.clamp(0, 255)).unwrap_or_default();
        }
        out[3] = u8::try_from((i32::from(pixel[3]) * weight + 127) / 255).unwrap_or(255);
        out
    }
}
