use super::surface::Surface;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::sub;
use eyre::Result;
use teamy_cancellation::CancellationScope;

/// Compact face adjacency with no allocation per vertex.
pub(super) struct Incidence {
    offsets: Vec<usize>,
    indices: Vec<u32>,
}

impl Incidence {
    pub(super) fn build(mesh: &Surface, cancel: &CancellationScope) -> Result<Self> {
        let mut offsets = vec![0; mesh.points.len() + 1];
        for (i, face) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            for &index in face {
                offsets[index as usize] += 1;
            }
        }
        let mut total = 0;
        for value in &mut offsets {
            total += *value;
            *value = total;
        }
        let mut indices = vec![0; total];
        for (i, face) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            let id = u32::try_from(i)?;
            for &index in face {
                let end = &mut offsets[index as usize];
                *end -= 1;
                indices[*end] = id;
            }
        }
        Ok(Self { offsets, indices })
    }
    pub(super) fn incident(&self, index: u32) -> &[u32] {
        let i = index as usize;
        &self.indices[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Opposite vertices must be the only common neighbors. Also disallow closing
    /// the last tetrahedron of a connected component or flipping a surviving face.
    pub(super) fn permits(&self, mesh: &Surface, from: u32, to: u32, point: [f32; 3]) -> bool {
        let left = self.incident(from);
        let right = self.incident(to);
        if left.len() < 3
            || right.len() < 3
            || (left.len() == 3 && right.len() == 3)
            || left.len() > 128
            || right.len() > 128
        {
            return false;
        }
        let mut common = 0;
        let mut incident = 0;
        for &face in left {
            let ids = mesh.faces[face as usize];
            if ids.contains(&to) {
                incident += 1;
            }
            // The face successor visits each neighbor once on an oriented closed surface.
            let next = if ids[0] == from {
                ids[1]
            } else if ids[1] == from {
                ids[2]
            } else {
                ids[0]
            };
            if next != to
                && right
                    .iter()
                    .any(|&id| mesh.faces[id as usize].contains(&next))
            {
                common += 1;
            }
        }
        if common != 2 || incident != 2 {
            return false;
        }
        for &face in left.iter().chain(right) {
            let ids = mesh.faces[face as usize];
            if ids.contains(&from) && ids.contains(&to) {
                continue;
            }
            let [a, b, c] = ids.map(|id| mesh.points[id as usize]);
            let before = cross(sub(b, a), sub(c, a));
            let [first, second, third] = ids.map(|id| {
                if id == from || id == to {
                    point
                } else {
                    mesh.points[id as usize]
                }
            });
            let after = cross(sub(second, first), sub(third, first));
            let area2 = f64::from(dot(after, after));
            let alignment = f64::from(dot(before, after));
            if area2 <= 1e-24
                || alignment <= 0.
                || alignment * alignment < 0.04 * f64::from(dot(before, before)) * area2
            {
                return false;
            }
        }
        true
    }

    pub(super) fn lock_neighbors(&self, mesh: &Surface, vertex: u32, locked: &mut [bool]) {
        for &id in self.incident(vertex) {
            for &point in &mesh.faces[id as usize] {
                locked[point as usize] = true;
            }
        }
    }
}
