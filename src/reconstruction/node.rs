use super::face_bounds::FaceBounds;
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
        faces: &mut [FaceBounds],
        output: &mut Vec<u32>,
        total: usize,
        nodes: &mut Vec<Self>,
        progress: &mut impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<usize> {
        let index = nodes.len();
        let start = output.len();
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        for (i, face) in faces.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            for k in 0..3 {
                low[k] = low[k].min(face.low[k]);
                high[k] = high[k].max(face.high[k]);
            }
        }
        nodes.push(Self {
            low,
            high,
            right: None,
            start,
            count: faces.len(),
        });
        if faces.len() > 8 {
            let axis = (1..3).fold(0, |prior, i| {
                if high[i] - low[i] > high[prior] - low[prior] {
                    i
                } else {
                    prior
                }
            });
            let middle = faces.len() / 2;
            faces.select_nth_unstable_by(middle, |a, b| {
                a.sum[axis].total_cmp(&b.sum[axis]).then(a.id.cmp(&b.id))
            });
            let (left, right) = faces.split_at_mut(middle);
            Self::build(left, output, total, nodes, progress, cancel)?;
            let next = Self::build(right, output, total, nodes, progress, cancel)?;
            nodes[index].right = Some(next);
        } else {
            // Leaf ranges are disjoint and visited in ascending order.
            // Count a face once, after committing its leaf's bounds.
            output.extend(faces.iter().map(|face| face.id));
            let done = output.len();
            if done == total || start / 16_384 != done / 16_384 {
                progress(done);
                cancel.bail_if_cancelled()?;
            }
        }
        Ok(index)
    }
    /// Conservative squared bound for triangle centers rounded in f32.
    /// Center selection compares distances in f64, like the CPU tree.
    pub(super) fn centroid_bound(&self, point: [f32; 3]) -> f64 {
        let mut sum = 0.;
        for (k, x) in point.into_iter().enumerate() {
            let lo = self.low[k];
            let hi = self.high[k];
            let pad = 8. * f32::EPSILON * lo.abs().max(hi.abs()).max(1.);
            let clamped = x.clamp(lo - pad, hi + pad);
            let delta = f64::from(x) - f64::from(clamped);
            sum += delta * delta;
        }
        sum
    }

    pub(super) fn distance2(&self, point: [f32; 3]) -> f32 {
        let delta = from_fn(|i| point[i] - point[i].clamp(self.low[i], self.high[i]));
        dot(delta, delta)
    }
}
