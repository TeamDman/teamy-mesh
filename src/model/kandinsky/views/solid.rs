use super::camera::Vec3;
use crate::asset::Asset;
use crate::asset::add;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::normalize;
use crate::asset::scale;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use std::array;
use teamy_cancellation::CancellationScope;

pub(super) struct Solid<'a> {
    pub(super) points: Vec<Vec3>,
    pub(super) faces: &'a [[usize; 3]],
    pub(super) normals: Vec<Vec3>,
    pub(super) smooth: Vec<Vec3>,
}

impl<'a> Solid<'a> {
    pub(super) fn new(asset: &'a Asset, cancel: &CancellationScope) -> Result<Self> {
        ensure!(
            asset.positions.len() <= 2_000_000 && asset.faces.len() <= 1_500_000,
            "The six views support up to 1.5 million triangles"
        );
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        let mut points = Vec::with_capacity(asset.positions.len());
        for (i, &[x, y, z]) in asset.positions.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let p = [x, -z, y];
            for axis in 0..3 {
                ensure!(p[axis].abs() <= 1e4, "Invalid geometry coordinates");
                low[axis] = low[axis].min(p[axis]);
                high[axis] = high[axis].max(p[axis]);
            }
            points.push(p);
        }
        let extent = sub(high, low).into_iter().fold(0_f32, f32::max);
        ensure!(extent > 1e-12, "Geometry has no spatial extent");
        let factor = extent.recip();
        let center = scale(add(scale(high, factor), scale(low, factor)), 0.5);
        for (i, p) in points.iter_mut().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            *p = sub(scale(*p, factor), center);
        }
        let mut smooth = vec![[0.; 3]; points.len()];
        let mut normals = Vec::with_capacity(asset.faces.len());
        for (index, face) in asset.faces.iter().enumerate() {
            if index.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = face.map(|i| points[i]);
            let normal = normalize(cross(sub(b, a), sub(c, a)));
            normals.push(normal);
            let edges: [Vec3; 3] =
                array::from_fn(|j| normalize(sub(points[face[(j + 1) % 3]], points[face[j]])));
            for j in 0..3 {
                let angle = (-dot(edges[j], edges[(j + 2) % 3])).clamp(-1., 1.).acos();
                let vertex = &mut smooth[face[j]];
                *vertex = add(*vertex, scale(normal, angle));
            }
        }
        for (i, n) in smooth.iter_mut().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            *n = normalize(*n);
        }
        Ok(Self {
            points,
            faces: &asset.faces,
            normals,
            smooth,
        })
    }
}
