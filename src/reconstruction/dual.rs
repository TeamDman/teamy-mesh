use super::field::Field;
use super::surface::Surface;
use crate::asset::add;
use crate::asset::dot;
use crate::asset::scale;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use std::array;
use teamy_cancellation::CancellationScope;

const MISSING: u32 = u32::MAX;
const LIMIT: usize = 4_000_000;

/// Stream the sign-changing cells in XYZ order. A quad spans the current
/// cell and three predecessors, so the index needs only two planes.
pub(super) struct Dual {
    side: usize,
    planes: [Vec<u32>; 2],
    points: Vec<[f32; 3]>,
    triangles: [Vec<[u32; 3]>; 6],
    quads: usize,
}

impl Field {
    pub(super) fn dual(&self, cancel: &CancellationScope) -> Result<Surface> {
        let mut surface = Dual::extract(
            self.side,
            |_| true,
            |i| 127.5 - f32::from(self.values[i]),
            |xyz| add(self.origin, scale(xyz, self.step)),
            cancel,
        )?;
        surface.separate_sheets(cancel)?;
        Ok(surface)
    }
}

impl Dual {
    pub(super) fn extract(
        side: usize,
        include: impl Fn(usize) -> bool,
        sample: impl Fn(usize) -> f32,
        world: impl Fn([f32; 3]) -> [f32; 3],
        cancel: &CancellationScope,
    ) -> Result<Surface> {
        Self::build::<true, false>(side, include, sample, world, cancel)
    }

    /// CPU replay of the device reduction tree. This is independent of
    /// the sequential recipe used by existing saved export settings.
    pub(super) fn device(
        side: usize,
        include: impl Fn(usize) -> bool,
        sample: impl Fn(usize) -> f32,
        world: impl Fn([f32; 3]) -> [f32; 3],
        cancel: &CancellationScope,
    ) -> Result<Surface> {
        Self::build::<true, true>(side, include, sample, world, cancel)
    }

    pub(super) fn shell(
        device: bool,
        side: usize,
        sample: impl Fn(usize) -> f32,
        world: impl Fn([f32; 3]) -> [f32; 3],
        cancel: &CancellationScope,
    ) -> Result<Vec<[f32; 3]>> {
        let mesh = if device {
            Self::build::<false, true>(side, |_| true, sample, world, cancel)?
        } else {
            Self::build::<false, false>(side, |_| true, sample, world, cancel)?
        };
        Ok(mesh.points)
    }

    fn build<const FACES: bool, const DEVICE: bool>(
        side: usize,
        include: impl Fn(usize) -> bool,
        sample: impl Fn(usize) -> f32,
        world: impl Fn([f32; 3]) -> [f32; 3],
        cancel: &CancellationScope,
    ) -> Result<Surface> {
        cancel.bail_if_cancelled()?;
        ensure!((3..=517).contains(&side), "Unsupported corner grid size");
        let mut builder = Self {
            side,
            planes: array::from_fn(|_| vec![MISSING; side * side]),
            points: Vec::new(),
            triangles: array::from_fn(|_| Vec::new()),
            quads: 0,
        };
        let nx = side * side;
        let offsets = [0, nx, side, nx + side, 1, nx + 1, side + 1, nx + side + 1];
        for x in 0..side - 1 {
            builder.planes.swap(0, 1);
            builder.planes[0].fill(MISSING);
            for y in 0..side - 1 {
                if y.is_multiple_of(8) {
                    cancel.bail_if_cancelled()?;
                }
                for z in 0..side - 1 {
                    let start = y * side + z;
                    let base = x * nx + start;
                    if !include(base) {
                        continue;
                    }
                    let first = sample(base) < 0.;
                    if offsets[1..]
                        .iter()
                        .all(|k| (sample(base + k) < 0.) == first)
                    {
                        continue;
                    }
                    let values = offsets.map(|k| sample(base + k));
                    let point = centroid::<DEVICE>([x, y, z], values, &world)?;
                    ensure!(
                        builder.points.len() < LIMIT,
                        "Dual grid exceeds 4M vertices"
                    );
                    builder.planes[0][start] = u32::try_from(builder.points.len())?;
                    builder.points.push(point);
                    if !FACES {
                        continue;
                    }
                    for axis in 0..3 {
                        if (values[1 << axis] < 0.) != first {
                            builder.quad::<DEVICE>(start, axis, !first)?;
                        }
                    }
                }
            }
        }
        ensure!(
            !FACES || builder.quads > 0,
            "No closed dual surface at this resolution"
        );
        let mut faces = Vec::with_capacity(2 * builder.quads);
        for mut part in builder.triangles {
            cancel.bail_if_cancelled()?;
            faces.append(&mut part);
        }
        Ok(Surface {
            points: builder.points,
            faces,
        })
    }

    fn quad<const DEVICE: bool>(&mut self, at: usize, axis: usize, flip: bool) -> Result<()> {
        // The two orthogonal grid directions follow the winding of the
        // crossing axis. Flipping at an exterior origin points outwards.
        let side = self.side;
        ensure!(
            (axis == 1 || at >= side) && (axis == 2 || !at.is_multiple_of(side)),
            "Dual crossing touches the grid boundary"
        );
        let [current, previous] = &self.planes;
        let owner = current[at];
        let mut ring = match axis {
            0 => [
                owner,
                current[at - side],
                current[at - side - 1],
                current[at - 1],
            ],
            1 => [owner, current[at - 1], previous[at - 1], previous[at]],
            _ => [owner, previous[at], previous[at - side], current[at - side]],
        };
        ensure!(
            !ring.contains(&MISSING),
            "Dual crossing is missing owner neighbor"
        );
        let diagonal = |i: usize, j: usize| {
            let delta = sub(self.points[ring[i] as usize], self.points[ring[j] as usize]);
            if DEVICE {
                // A halving reduction on three entries pairs x with z first.
                let [x, y, z] = delta;
                (x * x + z * z + y * y).sqrt()
            } else {
                dot(delta, delta).sqrt()
            }
        };
        if diagonal(1, 3) < diagonal(0, 2) {
            ring.rotate_left(1);
        }
        let [i, j, k, l] = ring;
        ensure!(self.quads < LIMIT, "Dual grid exceeds 8M faces");
        self.triangles[axis * 2].push(if flip { [i, k, j] } else { [i, j, k] });
        self.triangles[axis * 2 + 1].push(if flip { [i, l, k] } else { [i, k, l] });
        self.quads += 1;
        Ok(())
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Grid axes have at most 517 points"
)]
fn centroid<const DEVICE: bool>(
    cell: [usize; 3],
    values: [f32; 8],
    world: impl Fn([f32; 3]) -> [f32; 3],
) -> Result<[f32; 3]> {
    ensure!(
        values.iter().all(|v| v.is_finite() && *v != 0.),
        "Expected finite, nonzero corner distances"
    );
    let position = |i: usize| world(array::from_fn(|k| (cell[k] + ((i >> k) & 1)) as f32));
    let mut lanes = [[0.; 3]; 4];
    let mut count = 0_u8;
    for axis in [1, 2, 4] {
        // Each group of four parallel edges has the same four slots,
        // even if some edges contribute zero. Only the crossing count
        // determines the divisor.
        for (slot, i) in (0..8).filter(|i| i & axis == 0).enumerate() {
            let j = i | axis;
            if (values[i] < 0.) == (values[j] < 0.) {
                continue;
            }
            let t = (values[i] / (values[i] - values[j] + 1e-20)).clamp(0., 1.);
            let start = position(i);
            let end = position(j);
            let crossing = array::from_fn(|k| {
                let delta = end[k] - start[k];
                if t < 0.5 {
                    delta.mul_add(t, start[k])
                } else {
                    delta.mul_add(t - 1., end[k])
                }
            });
            let lane = if DEVICE { slot } else { 0 };
            lanes[lane] = add(lanes[lane], crossing);
            count += 1;
        }
    }
    ensure!(count != 0, "No crossings for dual vertex");
    let sum = if DEVICE {
        add(add(add(lanes[0], lanes[1]), lanes[2]), lanes[3])
    } else {
        lanes[0]
    };
    Ok(sum.map(|v| v / f32::from(count)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::cross;
    use std::collections::BTreeSet;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn four_lane_centroid_retains_empty_edge_slots() -> Result<()> {
        let values = [1., -2., -3., 4., 5., -6., 7., 8.];
        let world = |v: [f32; 3]| v.map(|x| x / 128.);
        let serial = centroid::<false>([15; 3], values, world)?;
        let device = centroid::<true>([15; 3], values, world)?;
        assert_eq!(
            serial.map(f32::to_bits),
            [0x3df7_5a15, 0x3df6_e266, 0x3df5_41d5]
        );
        assert_eq!(
            device.map(f32::to_bits),
            [0x3df7_5a15, 0x3df6_e265, 0x3df5_41d5]
        );
        Ok(())
    }

    fn cube(points: &[usize]) -> Field {
        let mut grid = Field {
            side: 5,
            origin: [-2.; 3],
            step: 1.,
            values: vec![0; 125],
        };
        for &i in points {
            grid.values[i] = 255;
        }
        grid
    }

    fn closed(surface: &Surface) {
        let mut edges = BTreeSet::new();
        for &[a, b, c] in &surface.faces {
            for (from, to) in [(a, b), (b, c), (c, a)] {
                assert_ne!(from, to);
                assert!(edges.insert((from, to)));
            }
        }
        for &(from, to) in &edges {
            assert!(edges.contains(&(to, from)));
        }
    }

    #[test]
    fn isolated_interior_sample_is_surrounded_by_an_outward_cube() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mesh = cube(&[62]).dual(&scope)?;
            assert_eq!((mesh.points.len(), mesh.faces.len()), (8, 12));
            closed(&mesh);
            for &[x, y, z] in &mesh.points {
                for v in [x, y, z] {
                    assert!((v.abs() - 1. / 6.).abs() < 1e-6);
                }
            }
            for face in mesh.faces {
                let [a, b, c] = face.map(|v| mesh.points[v as usize]);
                assert!(dot(a, cross(sub(b, a), sub(c, a))) > 0.);
            }
            Ok(())
        })
    }

    #[test]
    fn touching_faces_and_vertices_keep_paired_half_edges() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            for pair in [[31, 62], [31, 61], [31, 57], [31, 37]] {
                let mesh = cube(&pair).dual(&scope)?;
                assert_eq!(mesh.faces.len(), 24);
                closed(&mesh);
            }
            Ok(())
        })
    }

    #[test]
    fn open_and_cancelled_grids_do_not_produce_partial_meshes() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let _ = cube(&[2]).dual(&scope).expect_err("open grid");
            scope.request_cancel("Cancel grid");
            let _ = cube(&[62]).dual(&scope).expect_err("cancelled");
            Ok(())
        })
    }
}
