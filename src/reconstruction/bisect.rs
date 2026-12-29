//! Preserve the narrow-band support of the eight-neighbor estimator on
//! long cut faces. Traversal uses the original graph-cut boundary.
use super::surface::Surface;
use super::triangle_region::squared;
use crate::asset::add;
use crate::asset::scale;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

const LIMIT: usize = 8_000_000;

fn longest(points: [[f32; 3]; 3], limit: f32) -> Option<usize> {
    let mut best = None;
    let mut longest_edge = limit;
    for k in 0..3 {
        let size = squared(points[k], points[(k + 1) % 3]).sqrt();
        if size > longest_edge {
            longest_edge = size;
            best = Some(k);
        }
    }
    best
}

impl Surface {
    /// Leave the original vertex and material numbering untouched. Dense
    /// decoder surfaces usually need no subdivision or extra allocation.
    pub(super) fn divided(&self, limit: f32, cancel: &CancellationScope) -> Result<Option<Self>> {
        ensure!(limit.is_finite() && limit > 0., "Invalid bisection length");
        cancel.bail_if_cancelled()?;
        for (i, face) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if longest(face.map(|id| self.points[id as usize]), limit).is_some() {
                ensure!(
                    self.points.len() < LIMIT && self.faces.len() < LIMIT,
                    "Input too large for narrow-band subdivision"
                );
                let mut output = Self::default();
                output.points.try_reserve_exact(self.points.len())?;
                output.faces.try_reserve_exact(self.faces.len())?;
                for chunk in self.points.chunks(8192) {
                    cancel.bail_if_cancelled()?;
                    output.points.extend_from_slice(chunk);
                }
                for chunk in self.faces.chunks(8192) {
                    cancel.bail_if_cancelled()?;
                    output.faces.extend_from_slice(chunk);
                }
                output.bisect(limit, cancel)?;
                return Ok(Some(output));
            }
        }
        Ok(None)
    }

    pub(super) fn bisect(&mut self, limit: f32, cancel: &CancellationScope) -> Result<()> {
        ensure!(limit.is_finite() && limit > 0., "Invalid bisection length");
        for _ in 0..32 {
            cancel.bail_if_cancelled()?;
            let mut rest = Vec::new();
            rest.try_reserve_exact(self.faces.len())?;
            let mut first = Vec::new();
            let mut second = Vec::new();
            for (i, &face) in self.faces.iter().enumerate() {
                if i.is_multiple_of(4096) {
                    cancel.bail_if_cancelled()?;
                }
                let tri = face.map(|id| self.points[id as usize]);
                if let Some(k) = longest(tri, limit) {
                    ensure!(
                        self.faces.len() + first.len() < LIMIT && self.points.len() < LIMIT,
                        "Too many narrow-band subdivisions"
                    );
                    let next = (k + 1) % 3;
                    let end = face[(k + 2) % 3];
                    let mid = u32::try_from(self.points.len())?;
                    self.points.push(scale(add(tri[k], tri[next]), 0.5));
                    first.push([face[k], mid, end]);
                    second.push([mid, face[next], end]);
                } else {
                    rest.push(face);
                }
            }
            if first.is_empty() {
                return Ok(());
            }
            rest.try_reserve_exact(first.len() * 2)?;
            rest.append(&mut first);
            rest.append(&mut second);
            self.faces = rest;
        }
        eyre::bail!("Narrow-band edge subdivision limit reached");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::cross;
    use crate::asset::sub;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn split_limits_length_and_preserves_winding_and_area() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut patch = Surface {
                points: vec![[0.; 3], [1., 0., 0.], [0., 1., 0.]],
                faces: vec![[0, 1, 2]],
            };
            assert!(patch.divided(1.5, &scope)?.is_none());
            let split = patch.divided(0.24, &scope)?.expect("long input");
            assert_eq!(patch.faces.len(), 1);
            patch.bisect(0.24, &scope)?;
            assert_eq!(patch.faces, split.faces);
            assert_eq!(patch.points, split.points);
            let mut sum = 0.;
            for face in &patch.faces {
                let pts = face.map(|i| patch.points[i as usize]);
                assert!(longest(pts, 0.24).is_none());
                let [a, b, c] = pts;
                let area = cross(sub(b, a), sub(c, a))[2];
                assert!(area > 0.);
                sum += area;
            }
            assert!((sum - 1.).abs() < 1e-6);
            scope.request_cancel("stop long-edge splitting");
            let _ = patch
                .bisect(0.125, &scope)
                .expect_err("cancelled bisection");
            let _ = patch
                .divided(0.125, &scope)
                .expect_err("cancelled subdivision");
            Ok(())
        })
    }
}
