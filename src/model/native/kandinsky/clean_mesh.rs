use super::CleanupReport;
use super::surface::Surface;
use crate::asset::Asset;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use std::collections::HashMap;
use std::mem::take;
use tch::Device;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct CleanMesh {
    pub(super) vertices: Vec<[f32; 3]>,
    pub(super) faces: Vec<[u32; 3]>,
}

fn has_area([origin, second, third]: [[f32; 3]; 3]) -> bool {
    let delta = |p: [f32; 3]| -> [f64; 3] { from_fn(|i| f64::from(p[i]) - f64::from(origin[i])) };
    let [edge_a, edge_b] = [delta(second), delta(third)];
    (0..3).any(|i| {
        let j = (i + 1) % 3;
        (edge_a[i] * edge_b[j] - edge_a[j] * edge_b[i]).abs() > 0.
    })
}

impl CleanMesh {
    pub(super) fn download(surface: &Surface, cancel: &CancellationScope) -> Result<Self> {
        let n = usize::try_from(surface.vertices.size2()?.0)?;
        let m = usize::try_from(surface.faces.size2()?.0)?;
        ensure!(
            (5..=2_000_000).contains(&n) && (4..=2_000_000).contains(&m),
            "Empty or oversized reduced mesh"
        );
        let mut vertices = vec![[0_f32; 3]; n];
        let mut ids = vec![[0_i32; 3]; m];
        cancel.bail_if_cancelled()?;
        surface
            .vertices
            .f_to_device(Device::Cpu)?
            .f_contiguous()?
            .f_copy_data(vertices.as_flattened_mut(), n * 3)?;
        cancel.bail_if_cancelled()?;
        surface
            .faces
            .f_to_device(Device::Cpu)?
            .f_contiguous()?
            .f_copy_data(ids.as_flattened_mut(), m * 3)?;
        let mut faces = Vec::with_capacity(m);
        for (index, face) in ids.into_iter().enumerate() {
            if index.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let face = face.map(i32::cast_unsigned);
            ensure!(
                face.iter().all(|&v| (v as usize) < n),
                "Invalid reduced vertex"
            );
            faces.push(face);
        }
        ensure!(
            vertices.as_flattened().iter().all(|v| v.is_finite()),
            "Invalid reduced vertex position"
        );
        Ok(Self { vertices, faces })
    }
    pub(super) fn triangle(&self, index: usize) -> [[f32; 3]; 3] {
        self.faces[index].map(|v| self.vertices[v as usize])
    }
    /// Keep the first source face per unordered triple, except when a
    /// repeated triple is the entire connected component. Use exact zero
    /// area in float64, independently of the inspection tolerance.
    fn deduplicate(
        &mut self,
        report: &mut CleanupReport,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let mut groups = HashMap::with_capacity(self.faces.len());
        let mut counts = vec![0_u32; self.vertices.len()];
        for (i, face) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if !has_area(self.triangle(i)) {
                report.degenerate_triangles += 1;
                continue;
            }
            let mut key = *face;
            key.sort_unstable();
            let value = groups.entry(key).or_insert((i, 0_u32));
            value.1 += 1;
            for &v in face {
                counts[v as usize] += 1;
            }
        }
        let mut selected = vec![false; self.faces.len()];
        for (i, (face, (first, n))) in groups.into_iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let isolated = n > 1 && face.into_iter().all(|v| counts[v as usize] == n);
            selected[first] = !isolated;
            report.duplicate_triangles += (n - u32::from(!isolated)) as usize;
        }
        self.faces = take(&mut self.faces)
            .into_iter()
            .zip(selected)
            .filter_map(|(f, keep)| keep.then_some(f))
            .collect();
        ensure!(
            self.faces.len() >= 4,
            "Export cleanup left fewer than four faces"
        );
        Ok(())
    }
    fn compact(&mut self, cancel: &CancellationScope) -> Result<usize> {
        let n = self.vertices.len();
        let mut rank = vec![u32::MAX; n];
        for (i, face) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for &v in face {
                rank[v as usize] = 0;
            }
        }
        let mut target = 0;
        for (i, id) in rank.iter_mut().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if *id != 0 {
                continue;
            }
            *id = u32::try_from(target)?;
            let [x, y, z] = self.vertices[i];
            self.vertices[target] = [y, z, x];
            target += 1;
        }
        for (i, face) in self.faces.iter_mut().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            *face = face.map(|v| rank[v as usize]);
        }
        self.vertices.truncate(target);
        Ok(n - target)
    }
    pub(super) fn clean(
        &mut self,
        cancel: &CancellationScope,
        orient: impl FnOnce(&mut Self, &mut CleanupReport) -> Result<()>,
    ) -> Result<CleanupReport> {
        let mut report = CleanupReport {
            isolated_triangles: self.remove_isolated(cancel)?,
            ..CleanupReport::default()
        };
        orient(self, &mut report)?;
        self.deduplicate(&mut report, cancel)?;
        report.unused_vertices = self.compact(cancel)?;
        Ok(report)
    }
    pub(super) fn encode(&self, cancel: &CancellationScope) -> Result<(Tensor, Tensor, Vec<u8>)> {
        let bytes = Asset::encode_geometry(&self.vertices, &self.faces, cancel)?;
        let vertices = Tensor::f_from_slice(self.vertices.as_flattened())?.f_view([-1, 3])?;
        let ids: Vec<_> = self
            .faces
            .as_flattened()
            .iter()
            .map(|v| v.cast_signed())
            .collect();
        let faces = Tensor::f_from_slice(&ids)?.f_view([-1, 3])?;
        Ok((vertices, faces, bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::CleanMesh;
    use super::CleanupReport;
    use eyre::Result;
    use teamy_cancellation::CancellationToken;

    fn shell() -> CleanMesh {
        CleanMesh {
            vertices: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [0., 0., 1.],
                [0.1, 0.1, 0.1],
                [0.1, 0.1, 0.12],
                [0.11, 0.1, 0.11],
            ],
            faces: vec![
                [0, 2, 1],
                [0, 1, 3],
                [0, 3, 2],
                [1, 2, 3],
                [4, 5, 6],
                [6, 5, 4],
            ],
        }
    }
    #[test]
    fn disconnected_shell_is_removed_and_positions_are_cycled() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| {
            let mut mesh = shell();
            let report = mesh.clean(&cancel, |_, _| Ok(()))?;
            assert_eq!(report.isolated_triangles, 2);
            assert_eq!(report.unused_vertices, 3);
            assert_eq!(mesh.faces.len(), 4);
            assert_eq!(mesh.vertices[1], [0., 0., 1.]);
            Ok(())
        })
    }
    #[test]
    fn repeated_faces_use_the_first_winding_and_duplicate_only_islands_disappear() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| {
            let mut mesh = shell();
            mesh.faces.extend([[0, 1, 2], [1, 1, 3]]);
            let mut report = CleanupReport::default();
            mesh.deduplicate(&mut report, &cancel)?;
            assert_eq!(report.degenerate_triangles, 1);
            assert_eq!(report.duplicate_triangles, 3);
            assert_eq!(mesh.faces.len(), 4);
            assert_eq!(mesh.faces[0], [0, 2, 1]);
            Ok(())
        })
    }
}
