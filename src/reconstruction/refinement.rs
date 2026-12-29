use super::contact_index::ContactIndex;
use super::incidence::Incidence;
use super::projection::Projection;
use super::surface::Surface;
use crate::asset::add;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::scale;
use crate::asset::sub;
use eyre::Result;
use teamy_cancellation::CancellationScope;

impl Surface {
    /// Remove the grid staircase without changing connectivity. Smooth tangentially,
    /// follow the nearest original triangle and reject flips or outsized movement.
    pub(super) fn refine(
        &mut self,
        projection: &Projection<'_>,
        step: f32,
        checked: bool,
        cancel: &CancellationScope,
    ) -> Result<u64> {
        let mut contacts = checked
            .then(|| ContactIndex::build(self, cancel))
            .transpose()?;
        let adjacent = Incidence::build(self, cancel)?;
        for _ in 0..3 {
            let snapshot = self.points.clone();
            for (i, &position) in snapshot.iter().enumerate() {
                if i.is_multiple_of(128) {
                    cancel.bail_if_cancelled()?;
                }
                let id = u32::try_from(i)?;
                let incident = adjacent.incident(id);
                if incident.is_empty() || incident.len() > 128 {
                    continue;
                }
                let mut delta = [0.; 3];
                for &face in incident {
                    for vertex in self.faces[face as usize] {
                        delta = add(delta, sub(snapshot[vertex as usize], position));
                    }
                }
                let offset = scale(delta, 0.22 / f32::from(u16::try_from(incident.len())?));
                let query = if dot(offset, offset) <= step * step {
                    add(position, offset)
                } else {
                    position
                };
                let projected = projection.closest(query, cancel)?;
                let diff = sub(projected, position);
                if dot(diff, diff) > 4. * step * step {
                    continue;
                }
                for alpha in [0.96, 0.5, 0.25] {
                    let next = add(position, scale(diff, alpha));
                    if self.accepts(id, incident, next) {
                        if let Some(index) = &mut contacts
                            && !index.try_patch(self, &adjacent, [id, id], next, cancel)?
                        {
                            continue;
                        }
                        self.points[i] = next;
                        break;
                    }
                }
            }
        }
        Ok(contacts.map_or(0, |index| index.rejected))
    }

    fn accepts(&self, id: u32, incident: &[u32], next: [f32; 3]) -> bool {
        for &face in incident {
            let ids = self.faces[face as usize];
            let index = if ids[0] == id {
                0
            } else {
                usize::from(ids[1] != id) + 1
            };
            let first = self.points[ids[(index + 1) % 3] as usize];
            let second = self.points[ids[(index + 2) % 3] as usize];
            let normal = |p| cross(sub(first, p), sub(second, p));
            let before = normal(self.points[id as usize]);
            let after = normal(next);
            let alignment = f64::from(dot(before, after));
            let previous = f64::from(dot(before, before));
            let current = f64::from(dot(after, after));
            if alignment <= 0.
                || current <= 1e-24
                || current < 0.01 * previous
                || alignment * alignment < 0.16 * previous * current
            {
                return false;
            }
        }
        true
    }

    pub(super) fn referenced(&self, cancel: &CancellationScope) -> Result<Self> {
        let mut indices = vec![u32::MAX; self.points.len()];
        let mut result = Self::default();
        for (i, &face) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let mut triangle = [0; 3];
            for (value, source) in triangle.iter_mut().zip(face) {
                let index = source as usize;
                let slot = indices
                    .get_mut(index)
                    .ok_or_else(|| eyre::eyre!("Source triangle refers to a missing position"))?;
                if *slot == u32::MAX {
                    *slot = u32::try_from(result.points.len())?;
                    result.points.push(self.points[index]);
                }
                *value = *slot;
            }
            result.faces.push(triangle);
        }
        result.bounds(cancel)?;
        Ok(result)
    }
}
