use super::corner_groups::CornerGroups;
use super::fan::Fan;
use super::fan::next;
use super::incidence::Incidence;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

impl Surface {
    /// Closed centroids can touch along a grid edge or at a single
    /// vertex. Separate their face fans before trimming and smoothing.
    pub(super) fn separate_sheets(&mut self, cancel: &CancellationScope) -> Result<()> {
        cancel.bail_if_cancelled()?;
        let mut fixed = CornerGroups::new(self.faces.len() * 3)?;
        let mut choices = self.pair_edges(&mut fixed, cancel)?;
        if choices.is_empty() {
            return fixed.remap(self, cancel);
        }
        for pass in 1..=4 {
            cancel.bail_if_cancelled()?;
            let mut groups = fixed.clone();
            for (i, fan) in choices.iter().enumerate() {
                if i.is_multiple_of(4096) {
                    cancel.bail_if_cancelled()?;
                }
                for pair in fan.pairs {
                    groups.link(pair);
                }
            }
            if pass == 4 || !self.resolve_conflicts(&mut groups, &mut choices, cancel)? {
                return groups.remap(self, cancel);
            }
        }
        unreachable!()
    }

    fn pair_edges(&self, fixed: &mut CornerGroups, cancel: &CancellationScope) -> Result<Vec<Fan>> {
        let incidence = Incidence::build(self, cancel)?;
        let mut edges = Vec::new();
        let mut fans = Vec::new();
        for i in 0..self.points.len() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let low = u32::try_from(i)?;
            edges.clear();
            // Visit the smaller endpoint once, in face-corner order.
            for &face_id in incidence.incident(low) {
                let face = self.faces[face_id as usize];
                for j in 0..3 {
                    let a = face[j];
                    let b = face[(j + 1) % 3];
                    if a.min(b) == low {
                        edges.push((a.max(b), a > b, face_id * 3 + u32::try_from(j)?));
                    }
                }
            }
            edges.sort_unstable();
            for pair in edges.chunk_by(|a, b| a.0 == b.0) {
                match pair {
                    [(_, false, a), (_, true, b)] => fixed.link([*a, *b]),
                    [(high, false, a), (_, false, b), (_, true, c), (_, true, d)] => {
                        fans.push(Fan::new(self, [low, *high], [*a, *b, *c, *d]));
                    }
                    _ => {
                        eyre::bail!("Incomplete or inconsistently oriented dual crossing");
                    }
                }
            }
        }
        Ok(fans)
    }

    fn resolve_conflicts(
        &self,
        groups: &mut CornerGroups,
        choices: &mut [Fan],
        cancel: &CancellationScope,
    ) -> Result<bool> {
        let mut conflicts = Vec::new();
        for (i, fan) in choices.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let [[a, _], [b, _]] = fan.pairs;
            if groups.root(a) == groups.root(b) && groups.root(next(a)) == groups.root(next(b)) {
                ensure!(fan.margin.is_finite(), "Invalid sheet normals");
                conflicts.push(i);
            }
        }
        if conflicts.is_empty() {
            return Ok(false);
        }
        // Flip only the least certain pairings in each connected group.
        let mut links = CornerGroups::new(self.points.len())?;
        for &id in &conflicts {
            let [a, b] = choices[id].edge;
            links.join(a, b);
        }
        cancel.bail_if_cancelled()?;
        let mut least = vec![f32::INFINITY; self.points.len()];
        for &id in &conflicts {
            let slot = &mut least[links.root(choices[id].edge[0]) as usize];
            *slot = slot.min(choices[id].margin);
        }
        for id in conflicts {
            let minimum = least[links.root(choices[id].edge[0]) as usize];
            if choices[id].margin.to_bits() == minimum.to_bits() {
                choices[id].flip();
            }
        }
        Ok(true)
    }
}
