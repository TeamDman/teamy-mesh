use super::PostprocessReport;
use super::surface::Surface;
use crate::asset::DisjointSet;
use crate::sdk::Postprocess;
use crate::sdk::Progress;
use eyre::Result;
use teamy_cancellation::CancellationScope;

impl Surface {
    /// The pinned remesh node requests a fraction of the largest component
    /// measured in faces. It leaves the two sign-based filters disabled.
    fn trim(&mut self, result: &mut PostprocessReport, cancel: &CancellationScope) -> Result<()> {
        let mut components = DisjointSet::default();
        for i in 0..self.points.len() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            components.push();
        }
        for (i, &[a, b, c]) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            components.join(a as usize, b as usize);
            components.join(b as usize, c as usize);
        }
        let mut counts = vec![0_usize; self.points.len()];
        let mut largest = 0;
        for (i, face) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let id = components.root(face[0] as usize);
            counts[id] += 1;
            largest = largest.max(counts[id]);
        }
        let minimum = (largest / 100).max(1);
        for (i, &n) in counts.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            if n > 0 && n < minimum {
                result.removed_components += 1;
                result.removed_triangles += n;
            }
        }
        if result.removed_components == 0 {
            return Ok(());
        }

        // Compact in source order to preserve every retained vertex's
        // relative ID and the order of floating-point neighbor sums.
        let mut next = 0;
        let mut indices = vec![u32::MAX; self.points.len()];
        for (i, index) in indices.iter_mut().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            if counts[components.root(i)] >= minimum {
                self.points[next] = self.points[i];
                *index = u32::try_from(next)?;
                next += 1;
            }
        }
        self.points.truncate(next);
        let mut retained = 0;
        for i in 0..self.faces.len() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            let mapped = self.faces[i].map(|v| indices[v as usize]);
            if mapped[0] != u32::MAX {
                self.faces[retained] = mapped;
                retained += 1;
            }
        }
        self.faces.truncate(retained);
        Ok(())
    }

    pub(super) fn postprocess(
        &mut self,
        mode: Postprocess,
        mut report: impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<PostprocessReport> {
        cancel.bail_if_cancelled()?;
        let mut result = PostprocessReport {
            mode,
            input_triangles: self.faces.len(),
            ..PostprocessReport::default()
        };
        if mode == Postprocess::None {
            return Ok(result);
        }
        let mut stage = Progress::default();
        report(&mut stage, "Filtering small components");
        self.trim(&mut result, cancel)?;
        if mode == Postprocess::TrimSmooth {
            const PAIRS: usize = 20;
            stage.items_total = Some(PAIRS as u64);
            report(&mut stage, "Smoothing surface");
            self.taubin(
                PAIRS,
                |done| {
                    stage.items_done = done as u64;
                    report(&mut stage, "Smoothing surface");
                },
                cancel,
            )?;
            result.smoothing_pairs = PAIRS;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn floor_cutoff_keeps_the_exact_boundary_and_preserves_order() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut mesh = Surface {
                points: vec![[0.; 3]; 9],
                faces: vec![[3, 4, 5]; 399],
            };
            mesh.faces.extend([[0, 1, 2]; 2]);
            mesh.faces.extend([[6, 7, 8]; 3]);
            let result = mesh.postprocess(Postprocess::Trim, |_, _| {}, &scope)?;
            assert_eq!(result.input_triangles, 404);
            assert_eq!(
                (result.removed_components, result.removed_triangles),
                (1, 2)
            );
            assert_eq!((mesh.points.len(), mesh.faces.len()), (6, 402));
            assert_eq!(mesh.faces[0], [0, 1, 2]);
            assert_eq!(mesh.faces[401], [3, 4, 5]);
            Ok(())
        })
    }
}
