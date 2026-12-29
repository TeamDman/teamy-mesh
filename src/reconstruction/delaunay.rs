use super::tet_domain::TetDomain;
use super::tet_insert::TetInsert;
use eyre::Result;
use eyre::ensure;
use std::collections::HashSet;
use teamy_cancellation::CancellationScope;

type Point = [f64; 3];

/// The optional frame is retained when replaying a device tetrahedralization.
/// For points without a frame, build in an oversized box and discard its corners.
#[derive(Debug)]
pub(super) struct Delaunay {
    sites: Vec<Point>,
    pub(super) cells: Vec<[u32; 4]>,
    neighbors: Vec<[u32; 4]>,
    enclosing: Option<usize>,
}

fn enclosing_tetrahedron() -> [Point; 4] {
    let high = 4_194_304.;
    [
        [high, high, high],
        [-high, -high, high],
        [-high, high, -high],
        [high, -high, -high],
    ]
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Ten-bit locality hints for the bounded mesh frame, independent of predicates"
)]
fn locality(position: Point) -> u32 {
    let mut key = 0;
    for (axis, value) in position.into_iter().enumerate() {
        let slot = ((value + 1.) * 512.).clamp(0., 1023.) as u32;
        for bit in 0..10 {
            key |= ((slot >> bit) & 1) << (3 * bit + axis);
        }
    }
    key
}
impl Delaunay {
    pub(super) fn build(
        points: &[Point],
        outer: Option<[Point; 4]>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            (4..=120_000).contains(&points.len()),
            "Unsupported Delaunay site count"
        );
        let mut sites = Vec::with_capacity(points.len() + 4);
        sites.extend_from_slice(points);
        sites.extend(outer.unwrap_or_else(enclosing_tetrahedron));
        let mut seen = HashSet::with_capacity(sites.len());
        let mut ordered = Vec::with_capacity(points.len());
        for (i, &position) in sites.iter().enumerate() {
            if i.is_multiple_of(1024) {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                position
                    .iter()
                    .all(|&v| v == 0. || (1e-30..=1e8).contains(&v.abs())),
                "Unsafe coordinate for geometric predicates"
            );
            let key = position.map(|v| if v == 0. { 0 } else { v.to_bits() });
            ensure!(seen.insert(key), "Duplicate Delaunay site");
            if i < points.len() {
                ensure!(
                    position.iter().all(|v| v.abs() <= 2.),
                    "Site outside the mesh domain"
                );
                ordered.push((locality(position), u32::try_from(i)?));
            }
        }
        drop(seen);
        ordered.sort_unstable();
        let count = u32::try_from(points.len())?;
        let mut builder = TetInsert::new(&sites, count)?;
        for (i, (_, site)) in ordered.into_iter().enumerate() {
            if i.is_multiple_of(32) {
                cancel.bail_if_cancelled()?;
            }
            builder.insert(site, cancel)?;
        }
        let (cells, neighbors) = builder.finish(outer.is_none().then_some(count), cancel)?;
        if outer.is_none() {
            sites.truncate(points.len());
        }
        Ok(Self {
            sites,
            cells,
            neighbors,
            enclosing: outer.is_some().then_some(points.len()),
        })
    }
    pub(super) fn domain(&self) -> TetDomain<'_> {
        TetDomain {
            sites: &self.sites,
            cells: &self.cells,
            neighbors: &self.neighbors,
            enclosing: self.enclosing,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::determinant::orientation;
    use super::super::determinant::sphere;
    use super::*;
    use std::cmp::Ordering;
    use teamy_cancellation::CancellationToken;

    fn confirm(mesh: TetDomain<'_>) {
        let mut seen = HashSet::new();
        let mut covered = vec![false; mesh.sites.len()];
        for (i, &ids) in mesh.cells.iter().enumerate() {
            let mut key = ids;
            key.sort_unstable();
            assert!(seen.insert(key));
            let vertices = ids.map(|j| mesh.sites[j as usize]);
            assert_eq!(orientation(vertices), Ordering::Greater);
            for (point, &position) in mesh.sites.iter().enumerate() {
                if ids.iter().any(|&index| index as usize == point) {
                    covered[point] = true;
                } else {
                    assert_ne!(sphere(vertices, position), Ordering::Greater);
                }
            }
            for (side, &neighbor) in mesh.neighbors[i].iter().enumerate() {
                if neighbor == 0 {
                    continue;
                }
                let next = neighbor as usize - 1;
                assert!(mesh.neighbors[next].iter().any(|&v| v as usize == i + 1));
                for (slot, id) in ids.iter().enumerate() {
                    assert_eq!(mesh.cells[next].contains(id), slot != side);
                }
            }
        }
        assert!(covered.into_iter().all(|value| value));
    }

    #[test]
    fn random_jittered_sites_have_reciprocal_faces_and_empty_spheres() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut state = 654_321_u32;
            let mut draw = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f64::from(state) / f64::from(u32::MAX) - 0.5
            };
            for n in [4, 5, 10, 17, 32, 88] {
                let sites: Vec<_> = (0..n).map(|_| [draw(), draw(), draw()]).collect();
                for frame in [None, Some(enclosing_tetrahedron())] {
                    let mesh = Delaunay::build(&sites, frame, &scope)?;
                    confirm(mesh.domain());
                }
            }
            Ok(())
        })
    }

    #[test]
    fn co_spherical_cube_with_and_without_its_center() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut points: Vec<_> = (0..8)
                .map(|i| [0, 1, 2].map(|k| f64::from((i >> k) & 1)))
                .collect();
            let shell = Delaunay::build(&points, None, &scope)?;
            confirm(shell.domain());
            assert_eq!(shell.cells.len(), 6);
            points.push([0.5; 3]);
            let centered = Delaunay::build(&points, None, &scope)?;
            assert_eq!(centered.cells.len(), 12);
            confirm(centered.domain());
            Ok(())
        })
    }

    #[test]
    fn duplicate_flat_unbounded_and_cancelled_inputs_are_rejected() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut sites = [[0.; 3], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]];
            let _ = Delaunay::build(&sites, None, &scope).expect_err("coplanar sites");
            for value in [0., f64::NAN, 1e-55, 4.] {
                sites[3] = [-0., 0., value];
                let _ = Delaunay::build(&sites, None, &scope).expect_err("unsupported sites");
            }
            sites[3] = [0., 0., 1.];
            scope.request_cancel("stop tetrahedralization");
            let _ = Delaunay::build(&sites, None, &scope).expect_err("cancelled");
            Ok(())
        })
    }
}
