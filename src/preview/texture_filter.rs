use arbitrary::Arbitrary;
use facet::Facet;
use image::RgbImage;
use std::array::from_fn;
use std::sync::LazyLock;

/// Material sampling inside GLB faces. Geometry and coverage are unchanged.
#[derive(Clone, Copy, Debug, Facet, Arbitrary, PartialEq, Eq, Default)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum TextureFilter {
    /// Original inspection path, with one atlas texel per covered pixel.
    #[default]
    Nearest,
    /// Four texels. Blend albedo in linear light and data channels directly.
    Bilinear,
}

pub(super) static LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut table = [0.; 256];
    for (v, dst) in (0..=u8::MAX).zip(&mut table) {
        let x = f32::from(v) / 255.;
        *dst = if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        };
    }
    table
});

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Rounded, saturated 8-bit color and packed material channels"
)]
fn byte(value: f32) -> u8 {
    value.round().clamp(0., 255.) as u8
}

pub(super) fn srgb(value: f32) -> u8 {
    byte(
        255. * if value <= 0.003_130_8 {
            12.92 * value
        } else {
            1.055 * value.powf(1. / 2.4) - 0.055
        },
    )
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "Decoded texture dimensions are positive and bounded by 8192. Coordinates clamp to the edge texel centers."
)]
fn axis(value: f32, size: u32) -> (u32, u32, f32) {
    let x = (value * size as f32 - 0.5).clamp(0., (size - 1) as f32);
    let low = x.floor() as u32;
    (low, (low + 1).min(size - 1), x - low as f32)
}

impl TextureFilter {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "Clamped texture coordinates and validated decoded sizes as in the original renderer"
    )]
    pub(super) fn sample(
        self,
        base: &RgbImage,
        surface: &RgbImage,
        uv: [f32; 2],
    ) -> ([u8; 3], [u8; 3]) {
        let (width, height) = base.dimensions();
        let [u, v] = uv.map(|p| p.clamp(0., 1.));
        if self == Self::Nearest {
            let x = ((u * width as f32) as u32).min(width - 1);
            let y = ((v * height as f32) as u32).min(height - 1);
            return (base.get_pixel(x, y).0, surface.get_pixel(x, y).0);
        }
        let (x0, x1, horizontal) = axis(u, width);
        let (y0, y1, vertical) = axis(v, height);
        let positions = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];
        let colors = positions.map(|(x, y)| base.get_pixel(x, y).0);
        let data = positions.map(|(x, y)| surface.get_pixel(x, y).0);
        let mix = |[upper_left, upper_right, lower_left, lower_right]: [f32; 4]| {
            let top = upper_left + (upper_right - upper_left) * horizontal;
            let bottom = lower_left + (lower_right - lower_left) * horizontal;
            top + (bottom - top) * vertical
        };
        let table = &*LINEAR;
        let base = from_fn(|i| srgb(mix(colors.map(|rgb| table[usize::from(rgb[i])]))));
        let surface = from_fn(|i| byte(mix(data.map(|rgb| f32::from(rgb[i])))));
        (base, surface)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn albedo_is_linearized_but_roughness_is_not() {
        let image = RgbImage::from_fn(2, 2, |x, y| Rgb(if x == y { [0; 3] } else { [255; 3] }));
        let sample = |mode: TextureFilter, uv| mode.sample(&image, &image, uv);
        assert_eq!(
            sample(TextureFilter::Bilinear, [0.5, 0.5]),
            ([188; 3], [128; 3])
        );
        assert_eq!(sample(TextureFilter::Nearest, [0.5, 0.5]), ([0; 3], [0; 3]));
        for uv in [
            [0., 0.],
            [0.25, 0.25],
            [0.75, 0.25],
            [1., 0.],
            [0., 1.],
            [1., 1.],
            [-1., 3.],
        ] {
            assert_eq!(
                sample(TextureFilter::Bilinear, uv),
                sample(TextureFilter::Nearest, uv)
            );
        }
        for c in 0..=255 {
            let one = RgbImage::from_pixel(1, 1, Rgb([c; 3]));
            assert_eq!(
                TextureFilter::Bilinear.sample(&one, &one, [0.2, 0.8]),
                ([c; 3], [c; 3])
            );
        }
    }
}
