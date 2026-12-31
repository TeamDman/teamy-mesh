use super::Layout;
use super::SIZE;
use super::geometry::Geometry;
use crate::asset::dot;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

pub(super) struct Raster {
    pub(super) faces: Vec<i32>,
    pub(super) weights: Vec<[f32; 3]>,
    pub(super) positions: Vec<[f32; 3]>,
    pub(super) normals: Vec<[f32; 3]>,
    pub(super) degenerate: usize,
    pub(super) covered: usize,
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Clamped to a bounded nonnegative texture coordinate"
)]
fn bounds(tri: [f64; 3]) -> (usize, usize) {
    let lo = tri.into_iter().fold(f64::INFINITY, f64::min).ceil().max(0.);
    let hi = tri.into_iter().fold(f64::NEG_INFINITY, f64::max).floor() + 1.;
    (lo as usize, (hi.max(0.) as usize).min(SIZE))
}
fn mix(v: [[f32; 3]; 3], w: [f32; 3]) -> [f32; 3] {
    from_fn(|k| v[0][k] * w[0] + v[1][k] * w[1] + v[2][k] * w[2])
}
impl Raster {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Raster coordinates are below 2048, interpolants are unit weights stored as float32"
    )]
    pub(super) fn project(
        layout: &Layout,
        mesh: &Geometry,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let count = SIZE * SIZE;
        let mut out = Self {
            faces: vec![-1; count],
            weights: vec![[0.; 3]; count],
            positions: vec![[0.; 3]; count],
            normals: vec![[0.; 3]; count],
            degenerate: 0,
            covered: 0,
        };
        let mut budget = 256_000_000_usize;
        let size = f64::from(u32::try_from(SIZE)?);
        for (i, &ids) in layout.faces.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let uv = ids.map(|v| layout.uv[v as usize].map(f64::from));
            let xs = uv.map(|points| points[0] * size - 0.5);
            let ys = uv.map(|points| (1. - points[1]) * size - 0.5);
            let [x0, x1, x2] = xs;
            let [y0, y1, y2] = ys;
            let det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
            if det.abs() < 1e-12 {
                out.degenerate += 1;
                continue;
            }
            let (left, right) = bounds(xs);
            let (top, bottom) = bounds(ys);
            if left >= right || top >= bottom {
                continue;
            }
            let needed = (right - left) * (bottom - top);
            ensure!(
                budget >= needed,
                "UV raster work exceeds the bounded projection budget"
            );
            budget -= needed;
            let points = ids.map(|v| mesh.positions[v as usize]);
            let normals = ids.map(|v| mesh.normals[v as usize]);
            let face = i32::try_from(i)?;
            for y in top..bottom {
                if y.is_multiple_of(64) {
                    cancel.bail_if_cancelled()?;
                }
                let dy = f64::from(y as u16) - y2;
                for x in left..right {
                    let j = y * SIZE + x;
                    if out.faces[j] >= 0 {
                        continue;
                    }
                    let dx = f64::from(x as u16) - x2;
                    let first = ((y1 - y2) * dx + (x2 - x1) * dy) / det;
                    let second = ((y2 - y0) * dx + (x0 - x2) * dy) / det;
                    let third = 1. - first - second;
                    if first.min(second).min(third) < -1e-7 {
                        continue;
                    }
                    let weights = [first as f32, second as f32, third as f32];
                    out.faces[j] = face;
                    out.weights[j] = weights;
                    out.positions[j] = mix(points, weights);
                    let count = mix(normals, weights);
                    let length = dot(count, count).sqrt().max(1e-12);
                    out.normals[j] = count.map(|v| v / length);
                    out.covered += 1;
                }
            }
        }
        ensure!(out.covered > 0, "Empty UV atlas");
        Ok(out)
    }
}
