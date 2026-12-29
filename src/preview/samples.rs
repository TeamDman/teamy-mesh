//! A deterministic four-sample resolve for stills and settled orbit views.
//! Coverage is averaged separately, avoiding dark fringes on transparent PNGs.
use super::texture_filter::LINEAR;
use super::texture_filter::srgb;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use image::Rgba;
use image::RgbaImage;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Arbitrary, Facet)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Samples {
    /// Original single point at the pixel center.
    #[default]
    One,
    /// Four independent shaded samples at the quarter-pixel offsets.
    Four,
}

impl Samples {
    pub(super) const fn scale(self) -> u32 {
        match self {
            Self::One => 1,
            Self::Four => 2,
        }
    }

    /// Rasterized samples have binary coverage. Output straight-alpha sRGB.
    fn pixel(samples: [Rgba<u8>; 4]) -> Rgba<u8> {
        if samples.iter().all(|p| *p == samples[0]) {
            return samples[0];
        }
        let mut rgb = [0_f32; 3];
        let mut hits = 0_u8;
        for p in samples.into_iter().filter(|p| p[3] != 0) {
            for c in 0..3 {
                rgb[c] += LINEAR[usize::from(p[c])];
            }
            hits += 1;
        }
        if hits == 0 {
            return Rgba([0; 4]);
        }
        let [r, g, b] = rgb.map(|v| srgb(v / f32::from(hits)));
        Rgba([r, g, b, [0, 64, 128, 191, 255][usize::from(hits)]])
    }

    pub(super) fn resolve(self, frame: RgbaImage, cancel: &CancellationScope) -> Result<RgbaImage> {
        cancel.bail_if_cancelled()?;
        if self == Self::One {
            return Ok(frame);
        }
        let (width, height) = frame.dimensions();
        let mut result = RgbaImage::new(width / 2, height / 2);
        for (y, row) in result.enumerate_rows_mut() {
            cancel.bail_if_cancelled()?;
            for (x, _, value) in row {
                *value = Self::pixel(from_fn(|i| {
                    let (dx, dy) = [(0, 0), (1, 0), (0, 1), (1, 1)][i];
                    *frame.get_pixel(2 * x + dx, 2 * y + dy)
                }));
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn transparent_edges_keep_their_colour_and_mix_covered_samples_in_linear_light() {
        let clear = Rgba([0; 4]);
        let red = Rgba([255, 0, 0, 255]);
        let blue = Rgba([0, 0, 255, 255]);
        assert_eq!(Samples::pixel([clear; 4]), clear);
        assert_eq!(
            Samples::pixel([red, clear, clear, clear]),
            Rgba([255, 0, 0, 64])
        );
        assert_eq!(
            Samples::pixel([red, blue, clear, clear]),
            Rgba([188, 0, 188, 128])
        );
        assert_eq!(
            Samples::pixel([blue, blue, clear, blue]),
            Rgba([0, 0, 255, 191])
        );
        assert_eq!(Samples::pixel([blue; 4]), blue);
    }

    #[test]
    fn resolves_the_four_quadrants_without_mixing_neighbouring_pixels() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut input = RgbaImage::new(6, 4);
            input.put_pixel(3, 1, Rgba([1, 2, 3, 255]));
            input.put_pixel(4, 2, Rgba([4, 5, 6, 255]));
            assert_eq!(Samples::One.resolve(input.clone(), &scope)?, input);
            let result = Samples::Four.resolve(input.clone(), &scope)?;
            assert_eq!(result.dimensions(), (3, 2));
            assert_eq!(result.get_pixel(1, 0).0, [1, 2, 3, 64]);
            assert_eq!(result.get_pixel(2, 1).0, [4, 5, 6, 64]);
            assert_eq!(result.pixels().filter(|p| p[3] != 0).count(), 2);
            scope.request_cancel("test cancellation");
            let _ = Samples::Four.resolve(input, &scope).expect_err("cancelled");
            Ok(())
        })
    }
}
