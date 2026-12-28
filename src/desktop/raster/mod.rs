// SPDX-License-Identifier: MPL-2.0
// Adapted from Teamy Git 5aca4fd9b77b2b5408a4fe699c3a5087cbf7bc51, teamy-git-raster.
//! Paint the same clipped meshes as the native reader, on demand in
//! physical pixel coordinates. Headless screenshots need no window or graphics device.
#![forbid(unsafe_code)]

mod software_painter;
#[cfg(test)]
mod tests;
mod texture;
mod triangle;

use eframe::egui::epaint::Color32;
pub use software_painter::SoftwarePainter;

/// PNG expects straight alpha. Opaque frames can use the original bytes.
/// Keep this loop with the optimized pixel operations for both renderers.
#[must_use]
pub fn convert_alpha(pixels: &[Color32]) -> Option<Vec<[u8; 4]>> {
    if pixels.iter().all(|pixel| pixel.a() == 255) {
        return None;
    }
    Some(pixels.iter().map(Color32::to_srgba_unmultiplied).collect())
}
