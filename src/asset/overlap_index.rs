use super::OverlapCounts;
use super::overlap_bounds::OverlapBounds;
use super::overlap_node::OverlapNode;
use super::triangle_intersection::classify;
use super::triangle_intersection::triangle;
use super::triangle_intersection::valid;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

// Prevent pathological overlapping inputs from monopolizing the owner.
// A limit never turns a partial result into a clean bill of health.
const BASE_PAIRS: u64 = 1_500_000;
const BASE_VISITS: u64 = 24_000_000;

// Large sparse meshes need linear work even when no triangles intersect.
// Keep the original limits for small files and a hard cap for larger ones.
fn budget(faces: u64) -> (u64, u64) {
    let scale = faces.div_ceil(150_000).clamp(1, 10);
    (BASE_PAIRS * scale, BASE_VISITS * scale)
}

struct OverlapIndex<const D: usize> {
    tree: Vec<OverlapNode<D>>,
    order: Vec<usize>,
    boxes: Vec<OverlapBounds<D>>,
}

fn report(
    phase: &str,
    done: usize,
    total: usize,
    start: Instant,
    observe: &mut impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<()> {
    cancel.bail_if_cancelled()?;
    let mut tick = Progress {
        phase: phase.into(),
        items_done: u64::try_from(done)?,
        items_total: Some(u64::try_from(total)?),
        eta_basis: if done >= total.div_ceil(4) {
            EtaBasis::Items
        } else {
            EtaBasis::Unavailable
        },
        ..Progress::default()
    };
    tick.measure(start.elapsed());
    observe(&tick);
    cancel.bail_if_cancelled()?;
    Ok(())
}

pub(super) fn scan<const D: usize>(
    values: &[[f32; D]],
    faces: &[[usize; 3]],
    observe: &mut impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<OverlapCounts> {
    let mut index = OverlapIndex {
        tree: Vec::new(),
        order: Vec::with_capacity(faces.len()),
        boxes: Vec::with_capacity(faces.len()),
    };
    let start = Instant::now();
    let phase = if D == 2 {
        "Indexing UV bounds"
    } else {
        "Indexing surface bounds"
    };
    report(phase, 0, faces.len(), start, observe, cancel)?;
    for (id, &face) in faces.iter().enumerate() {
        if id.is_multiple_of(2048) {
            cancel.bail_if_cancelled()?;
        }
        index.boxes.push(OverlapBounds::of(face.map(|i| values[i])));
        if valid(triangle(values, face)) {
            index.order.push(id);
        }
    }
    if !index.order.is_empty() {
        OverlapNode::append(&mut index.tree, &mut index.order, &index.boxes, 0, cancel)?;
    }
    report(phase, faces.len(), faces.len(), start, observe, cancel)?;
    let (limit, _) = budget(u64::try_from(index.order.len())?);
    index.query(values, faces, observe, cancel, limit)
}

impl<const D: usize> OverlapIndex<D> {
    fn query(
        &self,
        values: &[[f32; D]],
        faces: &[[usize; 3]],
        observe: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
        pair_limit: u64,
    ) -> Result<OverlapCounts> {
        let start = Instant::now();
        let mut last = start;
        let phase = if D == 2 {
            "Checking UV overlap"
        } else {
            "Checking surface intersections"
        };
        let total = self.order.len();
        let (_, visit_limit) = budget(u64::try_from(total)?);
        let mut counts = OverlapCounts {
            skipped_degenerate: faces.len() - total,
            ..OverlapCounts::default()
        };
        let mut seen = vec![false; faces.len()];
        let mut visits = 0_u64;
        report(phase, 0, total, start, observe, cancel)?;
        'scan: for (slot, &id) in self.order.iter().enumerate() {
            let mut pos = 0;
            let left = triangle(values, faces[id]);
            while let Some(node) = self.tree.get(pos) {
                if visits.is_multiple_of(1024) {
                    cancel.bail_if_cancelled()?;
                    if last.elapsed() >= Duration::from_millis(400) {
                        report(phase, slot, total, start, observe, cancel)?;
                        last = Instant::now();
                    }
                }
                if visits >= visit_limit {
                    break 'scan;
                }
                visits += 1;
                if node.range.end <= slot + 1 || !node.bounds.intersects(self.boxes[id]) {
                    pos = node.next;
                    continue;
                }
                pos += 1;
                if node.next != pos {
                    continue;
                }
                for &other in &self.order[node.range.start.max(slot + 1)..node.range.end] {
                    if !self.boxes[id].intersects(self.boxes[other]) {
                        continue;
                    }
                    if counts.tested_pairs >= pair_limit {
                        break 'scan;
                    }
                    counts.tested_pairs += 1;
                    let right = triangle(values, faces[other]);
                    if let Some(hit) = classify(left, right, D == 2) {
                        counts.hit(&mut seen, id, other, hit);
                    }
                }
            }
            counts.examined_triangles += 1;
        }
        counts.complete = counts.examined_triangles == total;
        report(
            phase,
            counts.examined_triangles,
            total,
            start,
            observe,
            cancel,
        )?;
        Ok(counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn scan_budget_is_bounded_for_large_outputs() {
        assert_eq!(super::budget(0), (1_500_000, 24_000_000));
        assert_eq!(super::budget(20_000), super::budget(150_000));
        assert_eq!(super::budget(600_000), (6_000_000, 96_000_000));
        assert_eq!(super::budget(u64::MAX), (15_000_000, 240_000_000));
    }
    #[test]
    fn unique_pairs_ignore_degenerates_and_search_limits_are_explicit() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let values = [[0., 0.], [1., 0.], [0., 1.]];
            let mut faces = vec![[0, 1, 2]; 64];
            faces.push([0, 0, 0]);
            let all = scan(&values, &faces, &mut |_| {}, &scope)?;
            assert!(all.complete);
            assert_eq!(all.examined_triangles, 64);
            assert_eq!(all.affected_triangles, 64);
            assert_eq!(all.skipped_degenerate, 1);
            assert_eq!(all.overlapping_pairs, 2016);
            assert_eq!(all.coplanar_pairs, 0);
            assert_eq!(all.examples, (1..=12).map(|i| [0, i]).collect::<Vec<_>>());
            let mut index = OverlapIndex {
                tree: Vec::new(),
                order: (0..64).collect(),
                boxes: vec![OverlapBounds::of(values); 64],
            };
            OverlapNode::append(&mut index.tree, &mut index.order, &index.boxes, 0, &scope)?;
            let limited = index.query(&values, &faces, &mut |_| {}, &scope, 64)?;
            assert!(!limited.complete);
            assert_eq!(limited.tested_pairs, 64);
            assert_eq!(limited.overlapping_pairs, 64);
            assert_eq!(limited.examined_triangles, 1);
            Ok(())
        })
    }
    #[test]
    fn sparse_index_agrees_with_exhaustive_open_triangle_test() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut values = Vec::new();
            let mut faces = Vec::new();
            for n in 0..97_u16 {
                let x = f32::from(n * 11 % 53);
                let y = f32::from(n * 5 % 17);
                let i = values.len();
                values.extend([[x, y, 2.], [x + 3., y, 2.], [x, y + 7., 2.]]);
                faces.push([i, i + 1, i + 2]);
            }
            let all = scan(&values, &faces, &mut |_| {}, &scope)?;
            let mut pairs = Vec::new();
            for (id, &face) in faces.iter().enumerate() {
                for (j, &other) in faces.iter().enumerate().skip(id + 1) {
                    if classify(triangle(&values, face), triangle(&values, other), false).is_some()
                    {
                        pairs.push([id, j]);
                    }
                }
            }
            assert!(all.complete);
            assert!(all.tested_pairs < 1000);
            assert!(pairs.len() > 12);
            assert_eq!(all.overlapping_pairs, u64::try_from(pairs.len())?);
            assert_eq!(all.coplanar_pairs, all.overlapping_pairs);
            assert_eq!(all.examples, pairs[..12]);
            Ok(())
        })
    }
}
