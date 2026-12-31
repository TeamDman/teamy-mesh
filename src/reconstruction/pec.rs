//! Normal-cone chart segmentation. Each round reads the old cones and
//! applies the disjoint merges together. Ungrouped small islands can then
//! flow into an adjacent larger chart at the relaxed angle limit.
use super::normal_cone::NormalCone;
use super::pec_graph::PecGraph;
use super::surface::Surface;
use crate::asset::add;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::scale;
use crate::asset::sub;
use eyre::Result;
use teamy_cancellation::CancellationScope;

pub(super) struct Pec {
    pub labels: Vec<usize>,
    graph: PecGraph,
    normals: Vec<[f32; 3]>,
    weighted: Vec<[f32; 3]>,
}

impl Pec {
    pub(super) fn new(mesh: &Surface, cancel: &CancellationScope) -> Result<Self> {
        let graph = PecGraph::new(mesh, cancel)?;
        let labels = (0..mesh.faces.len()).collect();
        let mut weighted = Vec::with_capacity(mesh.faces.len());
        let mut normals = Vec::with_capacity(mesh.faces.len());
        for (i, face) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = face.map(|v| mesh.points[v as usize]);
            let area_vector = cross(sub(b, a), sub(c, a));
            let area = dot(area_vector, area_vector).sqrt() * 0.5;
            let normal = NormalCone::from_normal(area_vector).axis;
            normals.push(normal);
            weighted.push(scale(normal, area));
        }
        Ok(Self {
            labels,
            graph,
            normals,
            weighted,
        })
    }

    fn apply(&mut self, owners: &[usize], cancel: &CancellationScope) -> Result<()> {
        self.graph.contract(owners, cancel)?;
        for (i, id) in self.labels.iter_mut().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            *id = owners[*id];
        }
        Ok(())
    }

    pub(super) fn compact(&mut self, cancel: &CancellationScope) -> Result<usize> {
        let mut owners = vec![usize::MAX; self.labels.len()];
        for &id in &self.labels {
            owners[id] = 0;
        }
        let mut count = 0;
        for label in &mut owners {
            if *label == 0 {
                *label = count;
                count += 1;
            }
        }
        self.apply(&owners, cancel)?;
        Ok(count)
    }

    pub(super) fn cluster(&mut self, cancel: &CancellationScope) -> Result<()> {
        let owners = super::dense_charts::partition(&self.normals, &self.graph.pairs, cancel)?;
        self.apply(&owners, cancel)
    }

    pub(super) fn collapse(
        &mut self,
        mut round: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<()> {
        let mut cones: Vec<_> = self
            .normals
            .iter()
            .map(|&axis| NormalCone { axis, radius: 0. })
            .collect();
        for _ in 0..1024 {
            let owners = self.graph.proposals(&cones, None, cancel)?;
            let mut merged = 0;
            for (id, &owner) in owners.iter().enumerate() {
                if id != owner {
                    cones[owner] = cones[owner].combine(cones[id]);
                    merged += 1;
                }
            }
            if merged == 0 {
                break;
            }
            // The pinned progress callback uses the sparse label extent. This
            // value is only for qualification and is never shown as job progress.
            round(cones.len() - merged);
            self.apply(&owners, cancel)?;
            cones.truncate(1 + self.labels.iter().copied().max().unwrap_or_default());
        }
        Ok(())
    }

    pub(super) fn absorb(&mut self, cancel: &CancellationScope) -> Result<usize> {
        let mut count = self.compact(cancel)?;
        for _ in 0..16 {
            let mut cones = vec![NormalCone::default(); count];
            let mut sizes = vec![0_usize; count];
            for (i, &id) in self.labels.iter().enumerate() {
                if i.is_multiple_of(8192) {
                    cancel.bail_if_cancelled()?;
                }
                sizes[id] += 1;
                cones[id].axis = add(cones[id].axis, self.weighted[i]);
            }
            if sizes.iter().all(|&n| n >= 8) {
                break;
            }
            for cone in &mut cones {
                *cone = NormalCone::from_normal(cone.axis);
            }
            for (i, &id) in self.labels.iter().enumerate() {
                if i.is_multiple_of(8192) {
                    cancel.bail_if_cancelled()?;
                }
                cones[id].cover(self.normals[i]);
            }
            let next = self.graph.proposals(&cones, Some(&sizes), cancel)?;
            let mut owners: Vec<_> = (0..count).collect();
            for (id, &to) in next.iter().enumerate() {
                if next[to] == to || id > to {
                    owners[id] = to;
                }
            }
            if owners.iter().enumerate().all(|(i, &p)| p == i) {
                break;
            }
            for _ in 0..32 {
                let mut done = true;
                for i in 0..count {
                    let target = owners[owners[i]];
                    done &= target == owners[i];
                    owners[i] = target;
                }
                if done {
                    break;
                }
            }
            self.apply(&owners, cancel)?;
            count = self.compact(cancel)?;
        }
        Ok(count)
    }
}
