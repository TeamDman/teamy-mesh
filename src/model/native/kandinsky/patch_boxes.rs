//! Spatial filtering of disconnected patches. Small boxes must intersect
//! a triangle from a core surface. Two small patches never shield each other.
use super::clean_mesh::CleanMesh;
use crate::asset::DisjointSet;
use crate::asset::OverlapBounds;
use crate::asset::OverlapNode;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::normalize;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use std::mem::take;
use teamy_cancellation::CancellationScope;

type Bounds = OverlapBounds<3>;
type Point = [f64; 3];
fn difference(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] - b[i])
}
fn length(b: Bounds) -> f64 {
    let delta = difference(b.high.map(f64::from), b.low.map(f64::from));
    delta.into_iter().map(|d| d * d).sum::<f64>().sqrt()
}

fn crosses(points: [[f32; 3]; 3], bounds: Bounds) -> bool {
    if !Bounds::of(points).intersects(bounds) {
        return false;
    }
    let low = bounds.low.map(f64::from);
    let high = bounds.high.map(f64::from);
    let center = from_fn(|i| low[i].midpoint(high[i]));
    let radius = difference(high, center);
    let [first, second, third] = points.map(|p| difference(p.map(f64::from), center));
    let edges = [
        difference(second, first),
        difference(third, second),
        difference(first, third),
    ];
    let intersects = |axis: Point| {
        let project = |p: Point| p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2];
        let [x, y, z] = [first, second, third].map(project);
        let span =
            radius[0] * axis[0].abs() + radius[1] * axis[1].abs() + radius[2] * axis[2].abs();
        x.min(y).min(z) <= span && x.max(y).max(z) >= -span
    };
    let [edge_ab, edge_bc, _] = edges;
    let normal = [
        edge_ab[1] * edge_bc[2] - edge_ab[2] * edge_bc[1],
        edge_ab[2] * edge_bc[0] - edge_ab[0] * edge_bc[2],
        edge_ab[0] * edge_bc[1] - edge_ab[1] * edge_bc[0],
    ];
    intersects(normal)
        && edges.into_iter().all(|[x, y, z]| {
            intersects([0., z, -y]) && intersects([-z, 0., x]) && intersects([y, -x, 0.])
        })
}

/// Pack two vertex IDs, a face ID and the edge's direction in one word.
/// Both arrays have fewer than 2^21 entries at this boundary.
pub(super) fn patches(mesh: &CleanMesh, cancel: &CancellationScope) -> Result<Vec<usize>> {
    let n = mesh.faces.len();
    ensure!(
        n < 1 << 21 && mesh.vertices.len() < 1 << 21,
        "Patch index overflow"
    );
    let mut labels = DisjointSet::default();
    let mut edges = Vec::with_capacity(n * 3);
    let mut normals = Vec::with_capacity(n);
    for (i, &face) in mesh.faces.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let [start, second, third] = mesh.triangle(i);
        normals.push(normalize(cross(sub(second, start), sub(third, start))));
        labels.push();
        let id = u64::try_from(i)?;
        for j in 0..3 {
            let from = u64::from(face[j]);
            let to = u64::from(face[(j + 1) % 3]);
            let pair = (from.min(to) << 43) | (from.max(to) << 22);
            edges.push(pair | (id << 1) | u64::from(from > to));
        }
    }
    cancel.bail_if_cancelled()?;
    edges.sort_unstable();
    for (i, group) in edges.chunk_by(|a, b| a >> 22 == b >> 22).enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(
            group.len() <= 6,
            "Unsupported nonmanifold edge during spatial filtering"
        );
        let index = |word: u64| usize::try_from((word >> 1) & 0x1f_ffff);
        for (j, &left) in group.iter().enumerate() {
            for &right in &group[j + 1..] {
                let a = index(left)?;
                let b = index(right)?;
                if ((left ^ right) & 1) != 0 && dot(normals[a], normals[b]) > -1. {
                    labels.join(a, b);
                }
            }
        }
    }
    let mut ids = Vec::with_capacity(n);
    for i in 0..n {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        ids.push(labels.root(i));
    }
    Ok(ids)
}

fn candidates(boxes: &[Bounds], labels: &[usize], cancel: &CancellationScope) -> Result<Vec<bool>> {
    let mut combined = boxes[0];
    let mut patches = vec![None::<Bounds>; boxes.len()];
    for (i, (&label, &bounds)) in labels.iter().zip(boxes).enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        combined.extend(bounds);
        patches[label].get_or_insert(bounds).extend(bounds);
    }
    let threshold = 0.25 * length(combined);
    let mut best = (0, 0.);
    let mut small = vec![false; boxes.len()];
    for (id, entry) in patches.iter().enumerate() {
        if id.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        if let Some(bounds) = entry {
            let size = length(*bounds);
            small[id] = size < threshold;
            if size > best.1 {
                best = (id, size);
            }
        }
    }
    small[best.0] = false;
    Ok(small)
}

impl CleanMesh {
    pub(super) fn remove_isolated(&mut self, cancel: &CancellationScope) -> Result<usize> {
        let labels = patches(self, cancel)?;
        let mut boxes = Vec::with_capacity(labels.len());
        for i in 0..labels.len() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            boxes.push(Bounds::of(self.triangle(i)));
        }
        let mut remove = candidates(&boxes, &labels, cancel)?;
        if !remove.iter().any(|&v| v) {
            return Ok(0);
        }
        let mut order = Vec::new();
        let mut small = vec![None::<Bounds>; boxes.len()];
        for (i, &label) in labels.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if remove[label] {
                small[label].get_or_insert(boxes[i]).extend(boxes[i]);
            } else {
                order.push(i);
            }
        }
        ensure!(!order.is_empty(), "Missing core geometry");
        let mut tree = Vec::<OverlapNode<3>>::new();
        OverlapNode::append(&mut tree, &mut order, &boxes, 0, cancel)?;
        let mut visits = 0_u64;
        for (label, maybe) in small.into_iter().enumerate() {
            let Some(bounds) = maybe else { continue };
            let mut cursor = 0;
            while let Some(node) = tree.get(cursor) {
                if visits.is_multiple_of(1024) {
                    cancel.bail_if_cancelled()?;
                }
                visits += 1;
                ensure!(
                    visits <= 64_000_000,
                    "Spatial filter exceeded traversal budget"
                );
                if !bounds.intersects(node.bounds) {
                    cursor = node.next;
                    continue;
                }
                cursor += 1;
                if cursor == node.next
                    && order[node.range.clone()]
                        .iter()
                        .any(|&i| crosses(self.triangle(i), bounds))
                {
                    remove[label] = false;
                    break;
                }
            }
        }
        self.faces = take(&mut self.faces)
            .into_iter()
            .zip(&labels)
            .filter_map(|(face, &i)| (!remove[i]).then_some(face))
            .collect();
        Ok(labels.len() - self.faces.len())
    }
}

#[cfg(test)]
mod tests {
    use super::Bounds;
    use super::crosses;
    #[test]
    fn triangle_can_cut_box_without_containing_a_vertex() {
        let bounds = Bounds::of([[-0.1; 3], [0.1; 3], [0.; 3]]);
        assert!(crosses(
            [[1., 1., 0.], [-1., 1., 0.], [0., -1., 0.]],
            bounds
        ));
        assert!(!crosses(
            [[1., 1., 0.], [-0.1, 1., 0.], [1., -0.1, 0.]],
            bounds
        ));
    }
}
