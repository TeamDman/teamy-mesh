use super::centroid_index::CentroidIndex;
use super::face_bounds::FaceBounds;
use super::geometry_key::GeometryKey;
use super::node::Node;
use super::reduced_surface::ReducedSurface;
use super::source::Source;
use super::surface::Surface;
use crate::sdk::EtaBasis;
use eyre::Result;
use std::fmt;
use teamy_cancellation::CancellationScope;

/// One CPU projection index and an optional reduced surface. Every request
/// verifies and reads its source, including all materials. The index and
/// the reduced geometry share a source key and coordinate space.
#[derive(Default)]
pub struct AssemblySession {
    geometry: Option<GeometryKey>,
    centered: bool,
    pub(super) reduced: Option<ReducedSurface>,
    pub(super) faces: Vec<u32>,
    pub(super) nodes: Vec<Node>,
    pub(super) centroids: Option<CentroidIndex>,
}

impl fmt::Debug for AssemblySession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AssemblySession")
            .field("centered", &self.centered)
            .field("faces", &self.faces.len())
            .field("nodes", &self.nodes.len())
            .finish_non_exhaustive()
    }
}

impl AssemblySession {
    /// The first leaf pays for setting up all face bounds and splitting the
    /// root. Hold back a linear forecast until one full quarter is indexed.
    pub(super) fn eta(done: usize, total: usize) -> EtaBasis {
        if done < total.div_ceil(4) {
            EtaBasis::Unavailable
        } else {
            EtaBasis::Items
        }
    }

    pub(super) fn matches(&self, source: &Source, centered: bool) -> bool {
        self.geometry.as_ref() == Some(&source.key)
            && self.centered == centered
            && self.faces.len() == source.mesh.faces.len()
    }

    pub(super) fn prepare(
        &mut self,
        source: &Source,
        centered: bool,
        progress: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<()> {
        cancel.bail_if_cancelled()?;
        self.centroids = None;
        if self.matches(source, centered) {
            return Ok(());
        }
        // No live second index and no key on a partial or cancelled build.
        *self = Self::default();
        let mut next = Self::for_mesh(&source.mesh, progress, cancel)?;
        next.geometry = Some(source.key.clone());
        next.centered = centered;
        *self = next;
        Ok(())
    }

    /// Restrict the estimator to contour extraction. The material bake
    /// and all later revisions use the original geometry and exact index.
    pub(super) fn with_band<T>(
        &mut self,
        source: &Surface,
        pitch: f32,
        cancel: &CancellationScope,
        run: impl FnOnce(&Surface, &Self) -> Result<T>,
    ) -> Result<T> {
        if let Some(divided) = source.divided(4. * pitch, cancel)? {
            let mut local = Self::for_mesh(&divided, |_| {}, cancel)?;
            local.use_centroids(&divided, cancel)?;
            return run(&divided, &local);
        }
        self.use_centroids(source, cancel)?;
        let result = run(source, self);
        self.centroids = None;
        result
    }

    pub(super) fn use_centroids(
        &mut self,
        mesh: &Surface,
        cancel: &CancellationScope,
    ) -> Result<()> {
        eyre::ensure!(
            self.faces.len() == mesh.faces.len(),
            "Centroid query must use its own surface"
        );
        self.centroids = Some(CentroidIndex::new(mesh, cancel)?);
        Ok(())
    }

    pub(super) fn for_mesh(
        mesh: &Surface,
        mut progress: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut boxes = FaceBounds::prepare(mesh, cancel)?;
        let mut faces = Vec::new();
        faces.try_reserve_exact(boxes.len())?;
        let mut nodes = Vec::new();
        Node::build(
            &mut boxes,
            &mut faces,
            mesh.faces.len(),
            &mut nodes,
            &mut progress,
            cancel,
        )?;
        cancel.bail_if_cancelled()?;
        Ok(Self {
            geometry: None,
            centroids: None,
            centered: false,
            reduced: None,
            faces,
            nodes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn failed_band_fits_release_their_centroids_and_keep_the_original_index() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mesh = Surface {
                points: vec![[0.; 3], [0.001, 0., 0.], [0., 0.001, 0.]],
                faces: vec![[0, 1, 2]],
            };
            let mut session = AssemblySession::for_mesh(&mesh, |_| {}, &scope)?;
            let original = session.faces.as_ptr();
            let failed: Result<()> = session.with_band(&mesh, 0.01, &scope, |input, tree| {
                assert!(tree.centroids.is_some());
                assert_eq!(input.faces.as_ptr(), mesh.faces.as_ptr());
                scope.request_cancel("stop the estimator");
                scope.bail_if_cancelled()?;
                Ok(())
            });
            let _ = failed.expect_err("cancelled band fit");
            assert!(session.centroids.is_none());
            assert_eq!(session.faces.as_ptr(), original);
            Ok(())
        })
    }
}
