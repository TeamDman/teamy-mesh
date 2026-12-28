use super::surface::Surface;
use crate::asset::dot;
use eyre::Result;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

/// Interior nodes are stored in preorder. Their left child immediately follows.
pub(super) struct Node {
    low: [f32; 3],
    high: [f32; 3],
    pub(super) right: Option<usize>,
    pub(super) start: usize,
    pub(super) count: usize,
}
impl Node {
    pub(super) fn build(
        mesh: &Surface,
        ids: &mut [u32],
        start: usize,
        nodes: &mut Vec<Self>,
        progress: &mut impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<usize> {
        let index = nodes.len();
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        for (i, &id) in ids.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            for v in mesh.faces[id as usize] {
                let p = mesh.points[v as usize];
                for k in 0..3 {
                    low[k] = low[k].min(p[k]);
                    high[k] = high[k].max(p[k]);
                }
            }
        }
        nodes.push(Self {
            low,
            high,
            right: None,
            start,
            count: ids.len(),
        });
        if ids.len() > 8 {
            let axis = (1..3).fold(0, |prior, i| {
                if high[i] - low[i] > high[prior] - low[prior] {
                    i
                } else {
                    prior
                }
            });
            let center = |&id: &u32| {
                let [a, b, c] = mesh.faces[id as usize].map(|v| mesh.points[v as usize][axis]);
                a + b + c
            };
            let middle = ids.len() / 2;
            ids.select_nth_unstable_by(middle, |a, b| {
                center(a).total_cmp(&center(b)).then(a.cmp(b))
            });
            let (left, right) = ids.split_at_mut(middle);
            Self::build(mesh, left, start, nodes, progress, cancel)?;
            let next = Self::build(mesh, right, start + middle, nodes, progress, cancel)?;
            nodes[index].right = Some(next);
        } else {
            // Leaf ranges are disjoint and visited in ascending order.
            // Count a face once, after committing its leaf's bounds.
            let done = start + ids.len();
            if done == mesh.faces.len() || start / 16_384 != done / 16_384 {
                progress(done);
                cancel.bail_if_cancelled()?;
            }
        }
        Ok(index)
    }
    pub(super) fn distance2(&self, point: [f32; 3]) -> f32 {
        let delta = from_fn(|i| point[i] - point[i].clamp(self.low[i], self.high[i]));
        dot(delta, delta)
    }
}
