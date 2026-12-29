//! Select eight nearby triangle centroids before evaluating actual
//! distances, matching the CPU tree and device region tests in the
//! recorded Hybrid path. The ordinary projection uses the full surface.
use super::AssemblySession;
use super::surface::Surface;
use super::triangle_region;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

const COUNT: usize = 8;

struct Choices {
    nearest: [(f64, u32); COUNT],
    visits: usize,
}

impl Choices {
    fn limit(&self) -> f64 {
        self.nearest[COUNT - 1].0
    }
    fn insert(&mut self, distance: f64, face: u32) {
        let key = (distance, face);
        if key >= self.nearest[COUNT - 1] {
            return;
        }
        let mut at = COUNT - 1;
        while at > 0 && key < self.nearest[at - 1] {
            self.nearest[at] = self.nearest[at - 1];
            at -= 1;
        }
        self.nearest[at] = key;
    }
}

pub(super) struct CentroidIndex {
    centers: Vec<[f32; 3]>,
    radius: f64,
}
fn squared(p: [f32; 3], q: [f32; 3]) -> f64 {
    let delta = |k: usize| f64::from(p[k]) - f64::from(q[k]);
    delta(0).powi(2) + delta(1).powi(2) + delta(2).powi(2)
}
impl CentroidIndex {
    pub(super) fn new(mesh: &Surface, cancel: &CancellationScope) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let mut centers = Vec::new();
        centers.try_reserve_exact(mesh.faces.len())?;
        let mut radius = 0_f64;
        for (i, face) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = face.map(|j| mesh.points[j as usize]);
            let center = from_fn(|k| (a[k] + c[k] + b[k]) * (1. / 3.));
            centers.push(center);
            for corner in [a, b, c] {
                radius = radius.max(squared(center, corner));
            }
        }
        ensure!(
            !centers.is_empty() && radius.is_finite(),
            "Missing centroid samples"
        );
        Ok(Self {
            centers,
            radius: radius.sqrt() + 1e-5,
        })
    }

    fn search(
        &self,
        index: &AssemblySession,
        id: usize,
        point: [f32; 3],
        choices: &mut Choices,
        cancel: &CancellationScope,
    ) -> Result<()> {
        choices.visits += 1;
        if choices.visits.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
            ensure!(
                choices.visits < 65536,
                "Excessively overlapping centroid bounds"
            );
        }
        let node = &index.nodes[id];
        if let Some(right) = node.right {
            let left = id + 1;
            let first = index.nodes[left].centroid_bound(point);
            let second = index.nodes[right].centroid_bound(point);
            let order = if first <= second {
                [(left, first), (right, second)]
            } else {
                [(right, second), (left, first)]
            };
            for (child, bound) in order {
                if bound <= choices.limit() {
                    self.search(index, child, point, choices, cancel)?;
                }
            }
        } else {
            for &face in &index.faces[node.start..node.start + node.count] {
                choices.insert(squared(point, self.centers[face as usize]), face);
            }
        }
        Ok(())
    }

    pub(super) fn query(
        &self,
        mesh: &Surface,
        index: &AssemblySession,
        p: [f32; 3],
        limit: f32,
        cancel: &CancellationScope,
    ) -> Result<(f32, [f32; 3])> {
        // An omitted triangle farther than radius + limit from its
        // centroid cannot improve a capped distance in the narrow band.
        let extent = f64::from(limit).sqrt() + self.radius;
        let mut choices = Choices {
            nearest: [(extent * extent, u32::MAX); COUNT],
            visits: 0,
        };
        self.search(index, 0, p, &mut choices, cancel)?;
        let mut best = (limit, [0.; 3]);
        for (_, id) in choices.nearest {
            if id == u32::MAX {
                break;
            }
            let tri = mesh.faces[id as usize].map(|i| mesh.points[i as usize]);
            let hit = triangle_region::point(p, tri);
            let distance = triangle_region::squared(p, hit);
            if distance < best.0 {
                best = (distance, hit);
            }
        }
        ensure!(
            best.0.is_finite(),
            "No nearest triangle in the centroid index"
        );
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn centroid_order_uses_all_leaves_and_breaks_ties_by_face_id() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut mesh = Surface {
                points: Vec::new(),
                faces: Vec::new(),
            };
            for i in 0..57_u16 {
                let x = f32::from(i) / 64.;
                let first = 3 * u32::from(i);
                mesh.points.extend([[x, 0., 0.], [x, 1., 0.], [x, 0., 1.]]);
                mesh.faces.push([first, first + 1, first + 2]);
            }
            let tree = AssemblySession::for_mesh(&mesh, |_| {}, &scope)?;
            let index = CentroidIndex::new(&mesh, &scope)?;
            let query = [20.5 / 64., 0.125, 0.125];
            let mut picks = Choices {
                nearest: [(f64::INFINITY, u32::MAX); COUNT],
                visits: 0,
            };
            index.search(&tree, 0, query, &mut picks, &scope)?;
            assert_eq!(
                picks.nearest.map(|(_, i)| i),
                [20, 21, 19, 22, 18, 23, 17, 24]
            );
            let (d, h) = index.query(&mesh, &tree, query, f32::INFINITY, &scope)?;
            assert!((h[0] - 20. / 64.).abs() < 1e-6);
            assert!((d - 1. / 16384.).abs() < 1e-9);
            let (d, _) = index.query(&mesh, &tree, [2.; 3], 0.03125, &scope)?;
            assert!((d - 0.03125).abs() < 1e-9);
            scope.request_cancel("building centroid index");
            assert!(CentroidIndex::new(&mesh, &scope).is_err());
            Ok(())
        })
    }
}
