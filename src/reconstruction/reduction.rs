use super::contact_index::ContactIndex;
use super::incidence::Incidence;
use super::quadric::Quadric;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

impl Surface {
    pub(super) fn reduce(
        &mut self,
        target: usize,
        checked: bool,
        mut report: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<u64> {
        if self.faces.len() <= target {
            return Ok(0);
        }
        let mut metrics = vec![Quadric::default(); self.points.len()];
        for (i, face) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let plane = Quadric::plane(face.map(|v| self.points[v as usize]));
            for &vertex in face {
                let item = &mut metrics[vertex as usize];
                *item = item.plus(plane);
            }
        }
        let mut rejected = 0;
        let mut passes = 0;
        while self.faces.len() > target {
            passes += 1;
            ensure!(
                passes <= 160,
                "Reduction exceeded its pass budget. Choose a coarser remesh grid"
            );
            cancel.bail_if_cancelled()?;
            let prior = self.faces.len();
            let mut contacts = checked
                .then(|| ContactIndex::build(self, cancel))
                .transpose()?;
            self.collapse(&mut metrics, target, contacts.as_mut(), cancel)?;
            if let Some(index) = contacts {
                rejected += index.rejected;
            }
            if self.faces.len() == prior {
                break;
            }
            report(self.faces.len());
        }
        Ok(rejected)
    }

    fn ranked_edges(
        &self,
        metrics: &[Quadric],
        cancel: &CancellationScope,
    ) -> Result<Vec<Vec<[u32; 2]>>> {
        // Positive float bit patterns sort monotonically. Keeping the exponent and top
        // seven fraction bits gives stable cost buckets and bounded cancellation latency.
        let mut bins = vec![Vec::new(); 32768];
        for (i, &[a, b, c]) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for [first, second] in [[a, b], [b, c], [c, a]] {
                if first >= second {
                    continue;
                }
                let left = first as usize;
                let right = second as usize;
                let (_, cost) = metrics[left]
                    .plus(metrics[right])
                    .candidate(self.points[left], self.points[right]);
                ensure!(
                    cost.is_finite() && !cost.is_sign_negative(),
                    "Unstable edge cost"
                );
                bins[(cost.to_bits() >> 16) as usize].push([first, second]);
            }
        }
        Ok(bins)
    }

    fn collapse(
        &mut self,
        metrics: &mut Vec<Quadric>,
        target: usize,
        mut contacts: Option<&mut ContactIndex>,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let adjacency = Incidence::build(self, cancel)?;
        let mut locked = vec![false; self.points.len()];
        let mut parent: Vec<_> = (0..u32::try_from(self.points.len())?).collect();
        let mut remaining = self.faces.len();
        for (i, [first, second]) in self
            .ranked_edges(metrics, cancel)?
            .into_iter()
            .flatten()
            .enumerate()
        {
            if remaining <= target {
                break;
            }
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let left = first as usize;
            let right = second as usize;
            if locked[left] || locked[right] {
                continue;
            }
            let combined = metrics[left].plus(metrics[right]);
            let (point, _) = combined.candidate(self.points[left], self.points[right]);
            if !point.iter().all(|p| p.is_finite())
                || !adjacency.permits(self, first, second, point)
            {
                continue;
            }
            if let Some(index) = contacts.as_deref_mut()
                && !index.try_patch(self, &adjacency, [first, second], point, cancel)?
            {
                continue;
            }
            adjacency.lock_neighbors(self, first, &mut locked);
            adjacency.lock_neighbors(self, second, &mut locked);
            parent[right] = first;
            self.points[left] = point;
            metrics[left] = combined;
            remaining -= 2;
        }
        if remaining == self.faces.len() {
            return Ok(());
        }
        // Parents precede their children, and locked vertices cannot move twice.
        let mut next = 0;
        for i in 0..self.points.len() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            let source = parent[i] as usize;
            if source == i {
                self.points[next] = self.points[i];
                metrics[next] = metrics[i];
                parent[i] = u32::try_from(next)?;
                next += 1;
            } else {
                parent[i] = parent[source];
            }
        }
        self.points.truncate(next);
        metrics.truncate(next);
        let mut count = 0;
        for i in 0..self.faces.len() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = self.faces[i].map(|v| parent[v as usize]);
            if a != b && b != c && a != c {
                self.faces[count] = [a, b, c];
                count += 1;
            }
        }
        ensure!(
            count == remaining,
            "Topology changed unexpectedly during edge reduction"
        );
        self.faces.truncate(count);
        Ok(())
    }
}
