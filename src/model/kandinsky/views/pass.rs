//! A depth-tested, two-sided orthographic raster pass. Project into
//! pixel-centre coordinates, with increasing camera-space Z toward the eye.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "The integer scan rectangle is clipped to 512 square"
)]
use super::SIDE;
use super::camera::Camera;
use super::camera::Vec3;
use super::solid::Solid;
use crate::asset::add;
use crate::asset::dot;
use crate::asset::normalize;
use crate::asset::scale;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use half::f16;
use teamy_cancellation::CancellationScope;

pub(super) struct Pass {
    pub(super) normal: Vec<Vec3>,
    pub(super) position: Vec<Vec3>,
    pub(super) depth: Vec<f32>,
    pub(super) cosine: Vec<f32>,
}

fn half(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}
fn aov(n: Vec3) -> Vec3 {
    let encoded = n.map(|v| half((0.5 * v + 0.5).clamp(0., 1.)));
    let sum = half(encoded.into_iter().map(|v| half(v * v)).sum());
    let norm = half(half(sum.sqrt()) + half(1e-6));
    encoded.map(|v| half(v / norm))
}

fn span(a: f32, b: f32, c: f32) -> (usize, usize) {
    let start = a.min(b).min(c).ceil();
    let end = a.max(b).max(c).floor() + 1.;
    let limit = |v: f32| v.clamp(0., SIDE as f32) as usize;
    (limit(start), limit(end.max(start)))
}

fn area(u: Vec3, v: Vec3) -> f32 {
    u[0] * v[1] - u[1] * v[0]
}
fn blend([a, b, c]: [Vec3; 3], [wa, wb, wc]: Vec3) -> Vec3 {
    add(scale(a, wa), add(scale(b, wb), scale(c, wc)))
}

impl Pass {
    pub(super) fn render(
        solid: &Solid<'_>,
        camera: &Camera,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut vertices = Vec::with_capacity(solid.points.len());
        for row in solid.points.chunks(4096) {
            cancel.bail_if_cancelled()?;
            vertices.extend(row.iter().map(|&p| camera.project(p)));
        }
        let far = 1.5 + 3_f32.sqrt();
        let mut pass = Self {
            normal: vec![[0.; 3]; SIDE * SIDE],
            position: vec![[0.; 3]; SIDE * SIDE],
            depth: vec![far; SIDE * SIDE],
            cosine: vec![0.; SIDE * SIDE],
        };
        let mut work = 0_usize;
        let eye = scale(camera.axis, 1.5);
        for (id, face) in solid.faces.iter().enumerate() {
            if id.is_multiple_of(1024) {
                cancel.bail_if_cancelled()?;
            }
            let [first, second, third] = face.map(|j| vertices[j]);
            let edge_b = sub(second, first);
            let edge_c = sub(third, first);
            let det = area(edge_b, edge_c);
            if det.abs() <= 1e-12 {
                continue;
            }
            let (x0, x1) = span(first[0], second[0], third[0]);
            let (y0, y1) = span(first[1], second[1], third[1]);
            if x0 == x1 || y0 == y1 {
                continue;
            }
            let tests = (x1 - x0) * (y1 - y0);
            work += tests;
            if tests >= 4096 {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                work <= 120_000_000,
                "Six-view coverage exceeds the bounded work budget"
            );
            let front = if dot(solid.normals[id], camera.axis) < 0. {
                -1.
            } else {
                1.
            };
            let shade = aov(scale(solid.normals[id], front));
            let positions = face.map(|j| solid.points[j]);
            let normals = face.map(|j| solid.smooth[j]);
            for y in y0..y1 {
                for x in x0..x1 {
                    let offset = [x as f32 - first[0], y as f32 - first[1], 0.];
                    let wb = area(offset, edge_c) / det;
                    let wc = area(edge_b, offset) / det;
                    let wa = 1. - wb - wc;
                    if wa < 0. || wb < 0. || wc < 0. {
                        continue;
                    }
                    let index = y * SIDE + x;
                    let distance = 1.5 - (first[2] + wb * edge_b[2] + wc * edge_c[2]);
                    if distance >= pass.depth[index] {
                        continue;
                    }
                    let weights = [wa, wb, wc];
                    let position = blend(positions, weights);
                    let normal = normalize(blend(normals, weights));
                    let incidence = dot(sub(eye, position), normal) * front;
                    pass.position[index] = position.map(half);
                    pass.normal[index] = shade;
                    pass.depth[index] = distance;
                    pass.cosine[index] = half((0.5 + 0.5 * incidence).clamp(0., 1.));
                }
            }
        }
        cancel.bail_if_cancelled()?;
        let min = pass.depth.iter().copied().fold(far, f32::min);
        let max = pass.depth.iter().copied().fold(0., f32::max);
        for d in &mut pass.depth {
            *d = if max - min <= 1e-8 {
                0.
            } else {
                1. - (*d - min) / (max - min)
            };
        }
        Ok(pass)
    }
}
