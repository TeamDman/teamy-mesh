use super::AssemblySession;
use super::surface::Surface;
use crate::asset::add;
use crate::asset::scale;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Directed, sampled distances in the common world frame. Every vertex
/// and triangle centroid of the first surface queries the second.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct SurfaceDistance {
    pub vertices: usize,
    pub centroids: usize,
    pub rms: f64,
    pub peak: f32,
    pub peak_location: [f32; 3],
}

impl SurfaceDistance {
    pub(super) fn measure(
        from: &Surface,
        to: &Surface,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let _ = from.bounds(cancel)?;
        let _ = to.bounds(cancel)?;
        let index = AssemblySession::for_mesh(to, |_| {}, cancel)?;
        let mut sum = 0.;
        let mut peak2 = 0.;
        let mut peak_location = from.points[0];
        let centers = from.faces.iter().map(|face| {
            let [a, b, c] = face.map(|id| from.points[id as usize]);
            scale(add(add(a, b), c), 1. / 3.)
        });
        let locations = from.points.iter().copied().chain(centers);
        for (i, point) in locations.enumerate() {
            if i.is_multiple_of(256) {
                cancel.bail_if_cancelled()?;
            }
            let distance2 = index.distance2(to, point, cancel)?;
            if distance2 > peak2 {
                peak2 = distance2;
                peak_location = point;
            }
            sum += f64::from(distance2);
        }
        let vertices = from.points.len();
        let centroids = from.faces.len();
        let samples = u32::try_from(vertices + centroids)?;
        Ok(Self {
            vertices,
            centroids,
            rms: (sum / f64::from(samples)).sqrt(),
            peak: peak2.sqrt(),
            peak_location,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    fn tetrahedron(offset: f32) -> Surface {
        Surface {
            points: vec![
                [offset, 0., 0.],
                [offset + 1., 0., 0.],
                [offset, 1., 0.],
                [offset, 0., 1.],
            ],
            faces: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        }
    }

    #[test]
    fn point_to_surface_is_unaffected_by_face_order_and_detects_displacement() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let a = tetrahedron(0.);
            let mut b = tetrahedron(0.);
            b.faces.reverse();
            let same = SurfaceDistance::measure(&a, &b, &scope)?;
            assert_eq!((same.vertices, same.centroids), (4, 4));
            assert!(same.peak < 1e-6);
            let shifted = SurfaceDistance::measure(&a, &tetrahedron(2.), &scope)?;
            assert!(shifted.rms > 1. && (shifted.peak - 2.).abs() < 1e-6);
            Ok(())
        })
    }
}
