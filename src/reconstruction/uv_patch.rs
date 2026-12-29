use super::principal_plane;
use super::stretch::Stretch;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use std::collections::BTreeMap;
use teamy_cancellation::CancellationScope;

pub(super) struct UvPatch {
    pub vertices: Vec<[f64; 3]>,
    pub faces: Vec<[usize; 3]>,
    pub uv: Vec<[f64; 2]>,
    pub metrics: Stretch,
}

impl UvPatch {
    pub(super) fn project(
        mesh: &Surface,
        ids: &[usize],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut mapping = BTreeMap::new();
        for (i, &id) in ids.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            for vertex in mesh.faces[id] {
                mapping.insert(vertex, 0);
            }
        }
        let mut vertices = Vec::with_capacity(mapping.len());
        for (&id, to) in &mut mapping {
            *to = vertices.len();
            vertices.push(mesh.points[id as usize].map(f64::from));
        }
        let mut faces = Vec::with_capacity(ids.len());
        for (i, &id) in ids.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            faces.push(mesh.faces[id].map(|v| mapping[&v]));
        }
        ensure!(
            vertices.len() >= 3,
            "Chart has fewer than three distinct vertices"
        );
        let uv = principal_plane::project(&vertices, cancel)?;
        let metrics = Stretch::measure(&vertices, &uv, &faces, cancel)?;
        Ok(Self {
            vertices,
            faces,
            uv,
            metrics,
        })
    }
}
