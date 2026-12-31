//! Exact greedy farthest-point sampling on the 128³ detail lattice.
//! Distances are integers. Each subtree stores its most distant point.
//! Skip it when the new point cannot improve any of its nearest distances.
use eyre::Result;
use eyre::ensure;
use std::cmp::Reverse;
use std::ops::Range;
use teamy_cancellation::CancellationScope;

type Winner = (i32, Reverse<usize>);

struct SamplingTree {
    low: [i32; 3],
    high: [i32; 3],
    entries: Range<usize>,
    winner: Winner,
    children: Option<Box<[Self; 2]>>,
}

fn distance(first: [i32; 3], second: [i32; 3]) -> i32 {
    let [x, y, z] = first;
    (x - second[0]).pow(2) + (y - second[1]).pow(2) + (z - second[2]).pow(2)
}

impl SamplingTree {
    fn new(
        points: &[[i32; 3]],
        ids: &mut [usize],
        first: usize,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        if ids.len() > 512 {
            cancel.bail_if_cancelled()?;
        }
        let mut low = [128; 3];
        let mut high = [0; 3];
        for &index in ids.iter() {
            let p = points[index];
            for a in 0..3 {
                low[a] = low[a].min(p[a]);
                high[a] = high[a].max(p[a]);
            }
        }
        let children = if ids.len() > 24 {
            let span = [0, 1, 2].map(|a| high[a] - low[a]);
            let axis = if span[0] >= span[1] && span[0] >= span[2] {
                0
            } else {
                usize::from(span[2] > span[1]) + 1
            };
            let half = ids.len() / 2;
            ids.select_nth_unstable_by_key(half, |&i| points[i][axis]);
            let (a, b) = ids.split_at_mut(half);
            Some(Box::new([
                Self::new(points, a, first, cancel)?,
                Self::new(points, b, first + half, cancel)?,
            ]))
        } else {
            None
        };
        Ok(Self {
            low,
            high,
            entries: first..first + ids.len(),
            winner: (i32::MAX, Reverse(0)),
            children,
        })
    }

    fn update(
        &mut self,
        chosen: [i32; 3],
        points: &[[i32; 3]],
        order: &[usize],
        best: &mut [i32],
    ) -> Winner {
        let closest = [0, 1, 2].map(|a| chosen[a].clamp(self.low[a], self.high[a]));
        if distance(closest, chosen) >= self.winner.0 {
            return self.winner;
        }
        self.winner = if let Some(children) = &mut self.children {
            let left = children[0].update(chosen, points, order, best);
            left.max(children[1].update(chosen, points, order, best))
        } else {
            let mut winner = (-1, Reverse(0));
            for &i in &order[self.entries.clone()] {
                best[i] = best[i].min(distance(points[i], chosen));
                winner = winner.max((best[i], Reverse(i)));
            }
            winner
        };
        self.winner
    }
}

/// Return the reference indices for a sorted, unique list of occupied
/// voxels. The first point is always index zero. Equal distances prefer
/// the lowest input index, including ties on the final one-unit layer.
///
/// # Errors
/// Rejects out-of-range, duplicate or unsorted coordinates, impossible
/// counts and cancellation.
pub fn farthest_indices(
    points: &[[i32; 3]],
    count: usize,
    cancel: &CancellationScope,
) -> Result<Vec<usize>> {
    cancel.bail_if_cancelled()?;
    ensure!(
        (1..=128usize.pow(3)).contains(&points.len()) && (1..=points.len()).contains(&count),
        "Invalid sampling size"
    );
    ensure!(
        points.iter().flatten().all(|v| (0..128).contains(v))
            && points.windows(2).all(|p| p[0] < p[1]),
        "Expected sorted unique detail cells"
    );
    let mut ids: Vec<_> = (0..points.len()).collect();
    let mut tree = SamplingTree::new(points, &mut ids, 0, cancel)?;
    let mut best = vec![i32::MAX; points.len()];
    let mut selected = Vec::with_capacity(count);
    let mut next = 0;
    for i in 0..count {
        if i.is_multiple_of(64) {
            cancel.bail_if_cancelled()?;
        }
        selected.push(next);
        if i + 1 < count {
            let (dist, Reverse(index)) = tree.update(points[next], points, &ids, &mut best);
            ensure!(dist > 0, "Repeated selection");
            next = index;
        }
    }
    Ok(selected)
}
