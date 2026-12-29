use super::incidence::Incidence;
use super::surface::Surface;
use crate::asset::add;
use crate::asset::dot;
use crate::asset::scale;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

/// Rebuilt in single precision each round, with face planes accumulated
/// in corner-major order. The ordinary exporter keeps its f64 quadrics.
#[derive(Default)]
pub(super) struct MidpointMetrics {
    planes: Vec<[[f32; 4]; 4]>,
    boundary: Vec<bool>,
    pub(super) edges: Vec<[u32; 2]>,
}

pub(super) fn normal(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j].mul_add(b[k], -a[k] * b[j])
    })
}

pub(super) fn norm(v: [f32; 3]) -> f32 {
    dot(v, v).sqrt()
}

fn plane(axis: [f32; 3], at: [f32; 3]) -> [f32; 4] {
    [axis[0], axis[1], axis[2], -dot(axis, at)]
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let length = norm(v).max(1e-12);
    v.map(|x| x / length)
}

fn boundary_plane(a: [f32; 3], b: [f32; 3]) -> [[f32; 4]; 4] {
    let direction = unit(sub(b, a));
    let center = scale(add(a, b), 0.5);
    let mut short = 0;
    for k in 1..3 {
        if direction[k].abs() < direction[short].abs() {
            short = k;
        }
    }
    let mut helper = [0.; 3];
    helper[short] = 1.;
    let perpendicular = unit(sub(helper, scale(direction, direction[short])));
    let u = plane(perpendicular, center);
    let v = plane(normal(direction, perpendicular), center);
    from_fn(|i| from_fn(|j| (u[i] * u[j] + v[i] * v[j]) * 1000.))
}

impl MidpointMetrics {
    pub(super) fn build(
        mesh: &Surface,
        faces: &Incidence,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut result = Self {
            planes: vec![[[0.; 4]; 4]; mesh.points.len()],
            boundary: vec![false; mesh.points.len()],
            edges: Vec::new(),
        };
        result.edges.try_reserve(mesh.faces.len() * 3 / 2)?;
        let mut boundaries = Vec::new();
        let mut higher = Vec::new();
        for v in 0..mesh.points.len() {
            if v.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let id = u32::try_from(v)?;
            let touching = faces.incident(id);
            ensure!(
                touching.len() <= 512,
                "Midpoint vertex degree exceeds the supported range"
            );
            higher.clear();
            for &face in touching {
                higher.extend(
                    mesh.faces[face as usize]
                        .into_iter()
                        .filter(|&other| other > id),
                );
            }
            higher.sort_unstable();
            for group in higher.chunk_by(|a, b| a == b) {
                let other = group[0];
                if group.len() == 1 {
                    result.boundary[v] = true;
                    result.boundary[other as usize] = true;
                    boundaries.push([id, other]);
                }
                result.edges.push([id, other]);
            }
        }
        result.add_faces(mesh, cancel)?;
        for endpoint in 0..2 {
            for (i, &edge) in boundaries.iter().enumerate() {
                if i.is_multiple_of(4096) {
                    cancel.bail_if_cancelled()?;
                }
                let [a, b] = edge.map(|id| mesh.points[id as usize]);
                let target = &mut result.planes[edge[endpoint] as usize];
                for (to, from) in target
                    .iter_mut()
                    .flatten()
                    .zip(boundary_plane(a, b).into_iter().flatten())
                {
                    *to += from;
                }
            }
        }
        Ok(result)
    }

    fn add_faces(&mut self, mesh: &Surface, cancel: &CancellationScope) -> Result<()> {
        let mut normals = Vec::with_capacity(mesh.faces.len());
        for (i, face) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = face.map(|v| mesh.points[v as usize]);
            let vector = normal(sub(b, a), sub(c, a));
            let length = norm(vector);
            let n = if length > 1e-12 {
                vector.map(|x| x / length)
            } else {
                [0.; 3]
            };
            normals.push(plane(n, a));
        }
        for corner in 0..3 {
            for (i, (face, p)) in mesh.faces.iter().zip(&normals).enumerate() {
                if i.is_multiple_of(8192) {
                    cancel.bail_if_cancelled()?;
                }
                let metric = &mut self.planes[face[corner] as usize];
                for (row, x) in metric.iter_mut().zip(p) {
                    for (item, y) in row.iter_mut().zip(p) {
                        *item += x * y;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn evaluate(
        &self,
        mesh: &Surface,
        edge: [u32; 2],
        diagonal2: f32,
    ) -> Option<([f32; 3], f32)> {
        let [a, b] = edge.map(|v| v as usize);
        let start = mesh.points[a];
        let end = mesh.points[b];
        let length = norm(sub(end, start));
        if length * length <= diagonal2 * 1e-10 {
            return None;
        }
        let pos = match (self.boundary[a], self.boundary[b]) {
            (true, false) => start,
            (false, true) => end,
            _ => scale(add(start, end), 0.5),
        };
        let homogeneous = [pos[0], pos[1], pos[2], 1.];
        let mut cost = 0.;
        for ((left, right), factor) in self.planes[a].iter().zip(&self.planes[b]).zip(homogeneous) {
            let row = left
                .iter()
                .zip(right)
                .zip(homogeneous)
                .map(|((&l, &r), value)| (l + r) * value)
                .sum::<f32>();
            cost += row * factor;
        }
        let cost = cost.abs();
        let ceiling = if diagonal2 < 2.5e-13 {
            1.
        } else {
            4. * diagonal2
        };
        (cost < ceiling).then_some((pos, cost + 0.01 * length * length))
    }
}
