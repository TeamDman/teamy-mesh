use super::Layout;
use super::SIZE;
use super::edges::neighbors;
use super::projection::p95;
use super::raster::Raster;
use super::seam::edges;
use crate::asset::DisjointSet;
use crate::asset::dot;
use crate::asset::sub;
use eyre::Result;
use std::collections::HashMap;
use teamy_cancellation::CancellationScope;

#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "Normalized UV endpoints are quantized to unsigned 1e-8 units"
)]
fn islands(mesh: &Layout, field: &Raster, cancel: &CancellationScope) -> Result<Vec<usize>> {
    let keys: Vec<_> = mesh
        .uv
        .iter()
        .map(|v| v.map(|x| (f64::from(x) * 1e8).round_ties_even() as u32))
        .collect();
    let mut groups = DisjointSet::default();
    let mut owners = HashMap::new();
    for (i, &face) in mesh.faces.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let id = groups.push();
        for edge in edges(face) {
            let mut key = edge.map(|v| keys[v]);
            if key[0] > key[1] {
                key.swap(0, 1);
            }
            if let Some(other) = owners.insert(key, id) {
                groups.join(other, id);
            }
        }
    }
    drop(owners);
    let mut ids = Vec::with_capacity(field.faces.len());
    for chunk in field.faces.chunks(8192) {
        cancel.bail_if_cancelled()?;
        ids.extend(chunk.iter().map(|&f| {
            if f >= 0 {
                groups.root(f as usize) + 1
            } else {
                0
            }
        }));
    }
    Ok(ids)
}

fn pairs(i: usize, charts: &[usize]) -> impl Iterator<Item = usize> + '_ {
    [i + 1, i + SIZE].into_iter().filter(move |&j| {
        j < charts.len()
            && (j % SIZE != 0 || j == i + SIZE)
            && charts[i] != 0
            && charts[i] == charts[j]
    })
}

pub(super) struct Patches {
    pub(super) labels: Vec<u32>,
    pub(super) count: u32,
    pub(super) barriers: usize,
}
impl Patches {
    pub(super) fn new(mesh: &Layout, field: &Raster, cancel: &CancellationScope) -> Result<Self> {
        let charts = islands(mesh, field, cancel)?;
        let distance = |i: usize, j: usize| {
            let delta = sub(field.positions[i], field.positions[j]);
            dot(delta, delta).sqrt()
        };
        let mut spacing = Vec::with_capacity(2 * field.covered);
        for i in 0..charts.len() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            spacing.extend(pairs(i, &charts).map(|j| distance(i, j)));
        }
        let limit = (3. * p95(spacing)).max(1e-6);
        let mut barrier = vec![false; charts.len()];
        for i in 0..charts.len() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            for j in pairs(i, &charts) {
                if distance(i, j) > limit || dot(field.normals[i], field.normals[j]) < 0.5 {
                    barrier[i] = true;
                    barrier[j] = true;
                }
            }
        }
        let mut labels = vec![0_u32; charts.len()];
        let mut count = 0;
        let mut queue = Vec::new();
        let mut visited = 0_usize;
        let valid = |i: usize| charts[i] > 0 && !barrier[i];
        for i in 0..charts.len() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            if labels[i] != 0 || !valid(i) {
                continue;
            }
            count += 1;
            labels[i] = count;
            queue.push(i);
            while let Some(p) = queue.pop() {
                visited += 1;
                if visited.is_multiple_of(4096) {
                    cancel.bail_if_cancelled()?;
                }
                for j in neighbors(p, SIZE, 1) {
                    if labels[j] == 0 && valid(j) {
                        labels[j] = count;
                        queue.push(j);
                    }
                }
            }
        }
        Ok(Self {
            labels,
            count,
            barriers: barrier.iter().filter(|&&v| v).count(),
        })
    }
}
