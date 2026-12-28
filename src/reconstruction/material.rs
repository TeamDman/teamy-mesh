use super::sparse_volume::SparseVolume;
use image::RgbImage;
use std::array::from_fn;

pub(super) enum Material {
    Samples(Vec<[f32; 6]>),
    Volume(SparseVolume),
    Map {
        uv: Vec<[f32; 2]>,
        base: RgbImage,
        packed: RgbImage,
        factors: [f64; 2],
    },
}

impl Material {
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "UV coordinates and unit PBR values are clamped. Textures are at most 4096 pixels per side"
    )]
    pub(super) fn sample(
        &self,
        ids: [u32; 3],
        bary: [f32; 3],
        point: impl FnOnce() -> [f32; 3],
    ) -> [f32; 5] {
        let interpolate =
            |values: [f32; 3]| values[0] * bary[0] + values[1] * bary[1] + values[2] * bary[2];
        match self {
            Self::Volume(grid) => grid.sample(point()),
            Self::Samples(values) => from_fn(|i| interpolate(ids.map(|id| values[id as usize][i]))),
            Self::Map {
                uv,
                base,
                packed,
                factors,
            } => {
                let dim = |i: usize, n: u32| {
                    let value = interpolate(ids.map(|id| uv[id as usize][i])).clamp(0., 1.);
                    ((value * n as f32) as u32).min(n - 1)
                };
                let x = dim(0, base.width());
                let y = dim(1, base.height());
                let [red, green, blue] = base.get_pixel(x, y).0.map(|c| f32::from(c) / 255.);
                let [_, rough, metal] = packed.get_pixel(x, y).0;
                [
                    red,
                    green,
                    blue,
                    f32::from(metal) * factors[1] as f32 / 255.,
                    f32::from(rough) * factors[0] as f32 / 255.,
                ]
            }
        }
    }
}
