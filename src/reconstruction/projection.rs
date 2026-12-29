use super::AssemblySession;
use super::frame::Frame;
use super::nearest::Nearest;
use super::source::Source;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

pub(super) struct Projection<'a> {
    source: &'a Source,
    frame: Option<&'a Frame>,
    pub(super) session: &'a mut AssemblySession,
}

impl<'a> Projection<'a> {
    pub(super) fn new(
        source: &'a Source,
        frame: Option<&'a Frame>,
        session: &'a mut AssemblySession,
        progress: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        session.prepare(source, frame.is_some(), progress, cancel)?;
        Ok(Self {
            source,
            frame,
            session,
        })
    }

    pub(super) fn closest(&self, point: [f32; 3], cancel: &CancellationScope) -> Result<[f32; 3]> {
        let mut nearest = Nearest::default();
        self.session
            .search(&self.source.mesh, 0, point, &mut nearest, cancel)?;
        ensure!(nearest.distance2.is_finite(), "No source triangle found");
        Ok(self.projected(&nearest))
    }

    fn projected(&self, nearest: &Nearest) -> [f32; 3] {
        let [first, second, third] = nearest.ids.map(|id| self.source.mesh.points[id as usize]);
        let [a, b, c] = nearest.bary;
        from_fn(|i| first[i] * a + second[i] * b + third[i] * c)
    }

    pub(super) fn sample(&self, point: [f32; 3], cancel: &CancellationScope) -> Result<[f32; 5]> {
        let mut nearest = Nearest::default();
        self.session
            .search(&self.source.mesh, 0, point, &mut nearest, cancel)?;
        ensure!(
            nearest.distance2.is_finite(),
            "No source triangle found for the texture"
        );
        Ok(self.source.material.sample(nearest.ids, nearest.bary, || {
            let p = self.projected(&nearest);
            self.frame.map_or(p, |frame| frame.world(p))
        }))
    }
}

impl AssemblySession {
    pub(super) fn on_surface(
        &self,
        mesh: &Surface,
        point: [f32; 3],
        cancel: &CancellationScope,
    ) -> Result<[f32; 3]> {
        if let Some(index) = &self.centroids {
            return Ok(index.query(mesh, self, point, f32::INFINITY, cancel)?.1);
        }
        let mut nearest = Nearest::default();
        self.search(mesh, 0, point, &mut nearest, cancel)?;
        ensure!(nearest.distance2.is_finite(), "Missing closest point");
        let [first, second, third] = nearest.ids.map(|id| mesh.points[id as usize]);
        let [u, v, w] = nearest.bary;
        Ok(from_fn(|k| first[k] * u + second[k] * v + third[k] * w))
    }

    pub(super) fn distance2(
        &self,
        mesh: &Surface,
        point: [f32; 3],
        cancel: &CancellationScope,
    ) -> Result<f32> {
        self.capped_distance2(mesh, point, f32::INFINITY, cancel)
    }

    pub(super) fn capped_distance2(
        &self,
        mesh: &Surface,
        point: [f32; 3],
        limit: f32,
        cancel: &CancellationScope,
    ) -> Result<f32> {
        if let Some(index) = &self.centroids {
            return Ok(index.query(mesh, self, point, limit, cancel)?.0);
        }
        self.all_distance2(mesh, point, limit, cancel)
    }

    pub(super) fn all_distance2(
        &self,
        mesh: &Surface,
        point: [f32; 3],
        limit: f32,
        cancel: &CancellationScope,
    ) -> Result<f32> {
        let mut nearest = Nearest {
            distance2: limit,
            ..Nearest::default()
        };
        self.search(mesh, 0, point, &mut nearest, cancel)?;
        ensure!(
            nearest.distance2.is_finite(),
            "Missing surface for distance measurement"
        );
        Ok(nearest.distance2)
    }

    fn search(
        &self,
        mesh: &Surface,
        id: usize,
        point: [f32; 3],
        nearest: &mut Nearest,
        cancel: &CancellationScope,
    ) -> Result<()> {
        nearest.visits += 1;
        if nearest.visits.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
            ensure!(
                nearest.visits < 65536,
                "Excessively overlapping source triangles"
            );
        }
        let node = &self.nodes[id];
        if let Some(right) = node.right {
            let left = id + 1;
            let first = self.nodes[left].distance2(point);
            let second = self.nodes[right].distance2(point);
            let choices = if first <= second {
                [(left, first), (right, second)]
            } else {
                [(right, second), (left, first)]
            };
            for (index, distance) in choices {
                if distance < nearest.distance2 {
                    self.search(mesh, index, point, nearest, cancel)?;
                }
            }
        } else {
            for &index in &self.faces[node.start..node.start + node.count] {
                let ids = mesh.faces[index as usize];
                nearest.project(point, ids, ids.map(|v| mesh.points[v as usize]));
            }
        }
        Ok(())
    }
}
