//! Preserve the reference pin convention for small and large charts.
use super::uv_patch::UvPatch;
use eyre::Result;
use teamy_cancellation::CancellationScope;

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum()
}

impl UvPatch {
    fn diameter(&self) -> [usize; 2] {
        let farthest = |point| {
            let origin = self.vertices[point];
            let mut id = 0;
            let mut best = -1.;
            for (i, &other) in self.vertices.iter().enumerate() {
                let candidate = distance(origin, other);
                if candidate > best {
                    id = i;
                    best = candidate;
                }
            }
            id
        };
        let first = farthest(0);
        let second = farthest(first);
        [
            first,
            if first == second {
                usize::from(first == 0)
            } else {
                second
            },
        ]
    }

    pub(super) fn pins(&self, cancel: &CancellationScope) -> Result<[usize; 2]> {
        cancel.bail_if_cancelled()?;
        if self.vertices.len() <= 256 {
            return Ok(self.diameter());
        }
        let mut edges = Vec::with_capacity(self.faces.len() * 3);
        for (i, &[a, b, c]) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for [p, q] in [[a, b], [b, c], [c, a]] {
                edges.push([p.min(q), p.max(q)]);
            }
        }
        edges.sort_unstable();
        let mut boundary = vec![false; self.vertices.len()];
        for group in edges.chunk_by(|a, b| a == b) {
            if let [[a, b]] = group {
                boundary[*a] = true;
                boundary[*b] = true;
            }
        }
        let Some(at) = boundary.iter().position(|&v| v) else {
            return Ok(self.diameter());
        };
        let mut best = [at, at];
        let mut longest = 0.;
        for k in 0..3 {
            let mut low = at;
            let mut high = at;
            for (i, &present) in boundary.iter().enumerate() {
                if !present {
                    continue;
                }
                if self.vertices[i][k] < self.vertices[low][k] {
                    low = i;
                }
                if self.vertices[i][k] > self.vertices[high][k] {
                    high = i;
                }
            }
            let candidate = distance(self.vertices[low], self.vertices[high]);
            if candidate >= longest {
                longest = candidate;
                best = [low, high];
            }
        }
        Ok(best)
    }
}
