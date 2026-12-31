//! Manifold face adjacency and stable chart-edge order for parallel edge collapse.
use super::normal_cone::NormalCone;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

pub(super) struct PecGraph {
    pub(super) pairs: Vec<[usize; 2]>,
    work: usize,
    limit: usize,
}

impl PecGraph {
    pub(super) fn new(surface: &Surface, cancel: &CancellationScope) -> Result<Self> {
        ensure!(
            !surface.faces.is_empty() && surface.faces.len() <= 1_500_000,
            "Expected 1 to 1,500,000 triangles for an atlas"
        );
        let mut edges = Vec::with_capacity(surface.faces.len() * 3);
        for (id, &[a, b, c]) in surface.faces.iter().enumerate() {
            if id.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for [x, y] in [[a, b], [b, c], [c, a]] {
                edges.push(([x.min(y), x.max(y)], id));
            }
        }
        edges.sort_unstable();
        let mut pairs = Vec::new();
        for group in edges.chunk_by(|a, b| a.0 == b.0) {
            if let [(_, a), (_, b)] = group
                && a != b
            {
                pairs.push([*a, *b]);
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        Ok(Self {
            pairs,
            work: 0,
            limit: 96_000_000 * surface.faces.len().div_ceil(400_000),
        })
    }

    pub(super) fn contract(&mut self, owners: &[usize], cancel: &CancellationScope) -> Result<()> {
        for (i, pair) in self.pairs.iter_mut().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b] = pair.map(|id| owners[id]);
            *pair = [a.min(b), a.max(b)];
        }
        self.pairs.retain(|&[a, b]| a != b);
        self.pairs.sort_unstable();
        self.pairs.dedup();
        Ok(())
    }

    /// Each endpoint proposes its cheapest incident edge. Ties go to the
    /// lexicographically first pair. Ordinary rounds require a mutual choice.
    pub(super) fn proposals(
        &mut self,
        cones: &[NormalCone],
        small: Option<&[usize]>,
        cancel: &CancellationScope,
    ) -> Result<Vec<usize>> {
        cancel.bail_if_cancelled()?;
        self.work += self.pairs.len() + cones.len();
        ensure!(
            self.work <= self.limit,
            "PEC work limit reached. Reduce the triangle count or use the standard atlas"
        );
        let mut best = vec![(u32::MAX, usize::MAX); cones.len()];
        for (id, &[a, b]) in self.pairs.iter().enumerate() {
            if id.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let merged = cones[a].combine(cones[b]);
            if small.is_some() && merged.radius > 2. {
                continue;
            }
            let key = (merged.rank(), id);
            for end in [a, b] {
                if small.is_none_or(|sizes| sizes[end] < 8) {
                    best[end] = best[end].min(key);
                }
            }
        }
        let mut choices: Vec<_> = (0..cones.len()).collect();
        for (source, &(_, edge)) in best.iter().enumerate() {
            if let Some(&[a, b]) = self.pairs.get(edge) {
                if small.is_some() {
                    choices[source] = if source == a { b } else { a };
                } else if source == b
                    && best[a].1 == edge
                    && cones[a].combine(cones[b]).radius <= 1.
                {
                    choices[b] = a;
                }
            }
        }
        Ok(choices)
    }
}
