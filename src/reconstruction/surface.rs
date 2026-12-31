use crate::asset::add;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::normalize;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

/// Y-up triangle surface. Indices refer to positions until the atlas introduces UV seams.
#[derive(Clone, Debug, Default)]
pub(super) struct Surface {
    pub(super) points: Vec<[f32; 3]>,
    pub(super) faces: Vec<[u32; 3]>,
}
impl Surface {
    /// Atlas projection also accepts a planar triangle patch. Voxel and
    /// reconstruction paths require a nonzero extent along every axis.
    pub(super) fn extents(&self, cancel: &CancellationScope) -> Result<[[f32; 3]; 2]> {
        ensure!(
            !self.points.is_empty() && !self.faces.is_empty(),
            "Empty source mesh"
        );
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        for (n, point) in self.points.iter().enumerate() {
            if n.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for i in 0..3 {
                ensure!(
                    point[i].is_finite() && point[i].abs() <= 1e4,
                    "Invalid surface position"
                );
                low[i] = low[i].min(point[i]);
                high[i] = high[i].max(point[i]);
            }
        }
        Ok([low, high])
    }

    pub(super) fn bounds(&self, cancel: &CancellationScope) -> Result<[[f32; 3]; 2]> {
        let [low, high] = self.extents(cancel)?;
        ensure!(
            sub(high, low).into_iter().all(|v| v > 1e-6),
            "Reconstruction needs a surface with volume"
        );
        Ok([low, high])
    }

    pub(super) fn normals(&self, cancel: &CancellationScope) -> Result<Vec<[f32; 3]>> {
        let mut normals = vec![[0.; 3]; self.points.len()];
        for (i, face) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = face.map(|j| self.points[j as usize]);
            let face_normal = cross(sub(b, a), sub(c, a));
            ensure!(
                dot(face_normal, face_normal) > 0.,
                "Zero-area triangle after reduction"
            );
            for &index in face {
                let slot = &mut normals[index as usize];
                *slot = add(*slot, face_normal);
            }
        }
        for normal in &mut normals {
            *normal = normalize(*normal);
        }
        Ok(normals)
    }
}
