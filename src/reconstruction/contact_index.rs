//! Dynamic surface index used only by checked quadric reduction.
//! Faces remain in a fixed order throughout a pass. Each accepted patch refits
//! its leaf and all ancestors before the next edge is considered. Bounds can
//! grow but never shrink until the next pass rebuilds the tree.
use super::incidence::Incidence;
use super::surface::Surface;
use crate::asset::OverlapBounds;
use crate::asset::OverlapNode;
use crate::asset::contact;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

type Points = [[f32; 3]; 3];
type Bounds = OverlapBounds<3>;
const ROOT: usize = usize::MAX;

pub(super) struct ContactIndex {
    tree: Vec<OverlapNode<3>>,
    order: Vec<usize>,
    bounds: Vec<Bounds>,
    parents: Vec<usize>,
    leaves: Vec<usize>,
    live: Vec<Option<Points>>,
    moving: Vec<bool>,
    patch: Vec<(usize, Option<Points>)>,
    visits: u64,
    pub(super) rejected: u64,
}

impl ContactIndex {
    pub(super) fn build(mesh: &Surface, cancel: &CancellationScope) -> Result<Self> {
        let count = mesh.faces.len();
        ensure!(
            (1..=1_000_000).contains(&count),
            "Checked reduction requires 1 to 1,000,000 extracted faces. Choose a coarser grid"
        );
        cancel.bail_if_cancelled()?;
        let mut order: Vec<_> = (0..count).collect();
        let mut tree = Vec::new();
        let mut live = Vec::with_capacity(count);
        let mut bounds = Vec::with_capacity(count);
        for (i, &face) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            let triangle = face.map(|v| mesh.points[v as usize]);
            bounds.push(Bounds::of(triangle));
            live.push(Some(triangle));
        }
        OverlapNode::append(&mut tree, &mut order, &bounds, 0, cancel)?;
        let mut parents = vec![ROOT; tree.len()];
        let mut leaves = vec![ROOT; count];
        for (i, node) in tree.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if node.next == i + 1 {
                for &id in &order[node.range.clone()] {
                    leaves[id] = i;
                }
            } else {
                let left = i + 1;
                let right = tree[left].next;
                parents[left] = i;
                parents[right] = i;
            }
        }
        Ok(Self {
            tree,
            order,
            bounds,
            parents,
            leaves,
            live,
            moving: vec![false; count],
            patch: Vec::new(),
            visits: 0,
            rejected: 0,
        })
    }

    fn avoids_contacts(&mut self, cancel: &CancellationScope) -> Result<bool> {
        for (offset, (_, proposal)) in self.patch.iter().enumerate() {
            if offset.is_multiple_of(16) {
                cancel.bail_if_cancelled()?;
            }
            let Some(face) = *proposal else { continue };
            let limit = Bounds::of(face);
            // All surviving faces of a trial share the proposed vertex. They
            // may still fold over another triangle in the same fan.
            for (_, earlier) in &self.patch[..offset] {
                if let Some(other) = earlier
                    && contact(face, *other)
                {
                    return Ok(false);
                }
            }
            let mut pos = 0;
            while let Some(node) = self.tree.get(pos) {
                if self.visits.is_multiple_of(1024) {
                    cancel.bail_if_cancelled()?;
                    ensure!(
                        self.visits < 300_000_000,
                        "Checked collapse exceeded the triangle search budget. Choose a coarser grid"
                    );
                }
                self.visits += 1;
                if !node.bounds.intersects(limit) {
                    pos = node.next;
                    continue;
                }
                pos += 1;
                if node.next != pos {
                    continue;
                }
                for &id in &self.order[node.range.clone()] {
                    if !self.moving[id]
                        && self.bounds[id].intersects(limit)
                        && let Some(other) = self.live[id]
                        && contact(face, other)
                    {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    fn commit(&mut self) {
        for &(id, face) in &self.patch {
            self.live[id] = face;
            if let Some(points) = face {
                let bound = Bounds::of(points);
                self.bounds[id] = bound;
                let mut slot = self.leaves[id];
                while slot != ROOT {
                    self.tree[slot].bounds.extend(bound);
                    slot = self.parents[slot];
                }
            }
        }
    }

    /// Distinct endpoints remove two faces when contracting an edge. Equal
    /// endpoints move one vertex during refinement without removing any faces.
    /// The caller has already checked the link and face orientation.
    pub(super) fn try_patch(
        &mut self,
        mesh: &Surface,
        adjacency: &Incidence,
        [first, second]: [u32; 2],
        point: [f32; 3],
        cancel: &CancellationScope,
    ) -> Result<bool> {
        self.patch.clear();
        for &index in adjacency
            .incident(first)
            .iter()
            .chain(adjacency.incident(second))
        {
            let id = index as usize;
            if self.moving[id] {
                continue;
            }
            self.moving[id] = true;
            let ids = mesh.faces[id];
            let changed = if first != second && ids.contains(&first) && ids.contains(&second) {
                None
            } else {
                Some(ids.map(|v| {
                    if v == first || v == second {
                        point
                    } else {
                        mesh.points[v as usize]
                    }
                }))
            };
            self.patch.push((id, changed));
        }
        let permitted = self.avoids_contacts(cancel)?;
        if permitted {
            self.commit();
        } else {
            self.rejected += 1;
        }
        for &(id, _) in &self.patch {
            self.moving[id] = false;
        }
        Ok(permitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn earlier_moves_are_visible_across_subtrees_and_rejections_leave_no_edits() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut mesh = Surface::default();
            // The first surface starts far to the left of the second. Both
            // later proposals reach into initially empty space around x=0.
            mesh.points.extend([
                [-5., 1., 0.],
                [-5., -1., 0.],
                [-4., 0., 0.],
                [5., 0., 1.],
                [5., 0., -1.],
                [4., 0., 0.],
                [12., 0., 0.],
            ]);
            mesh.faces.extend([[0, 1, 2], [3, 4, 5]]);
            for i in 0..62_u16 {
                let x = if i < 31 { -1000. } else { 1000. };
                let y = 40. + f32::from(i);
                let j = u32::try_from(mesh.points.len())?;
                mesh.points
                    .extend([[x, y, 0.], [x, y + 0.5, 0.], [x + 0.5, y, 0.]]);
                mesh.faces.push([j, j + 1, j + 2]);
            }
            let mut check = ContactIndex::build(&mesh, &scope)?;
            let adjacency = Incidence::build(&mesh, &scope)?;
            assert_ne!(check.leaves[0], check.leaves[1]);
            assert!(check.try_patch(&mesh, &adjacency, [2, 6], [1., 0., 0.], &scope)?);
            let state = check.live.clone();
            assert!(!check.try_patch(&mesh, &adjacency, [5, 6], [-1., 0., 0.], &scope)?);
            assert_eq!(check.live, state);
            assert!(check.try_patch(&mesh, &adjacency, [5, 6], [1.5, 0., 0.], &scope)?);
            assert_eq!(check.rejected, 1);
            assert!(check.moving.iter().all(|&v| !v));
            Ok(())
        })
    }
    #[test]
    fn coplanar_folds_inside_a_trial_are_rejected() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mesh = Surface {
                points: vec![
                    [0., 0., 0.],
                    [1., 0., 0.],
                    [0., 1., 0.],
                    [0.25, 0., 0.],
                    [0., 0.25, 0.],
                    [10., 10., 0.],
                ],
                faces: vec![[0, 1, 2], [5, 3, 4]],
            };
            let adjacency = Incidence::build(&mesh, &scope)?;
            let mut check = ContactIndex::build(&mesh, &scope)?;
            assert!(!check.try_patch(&mesh, &adjacency, [0, 5], [0., 0., 0.], &scope)?);
            Ok(())
        })
    }
}
