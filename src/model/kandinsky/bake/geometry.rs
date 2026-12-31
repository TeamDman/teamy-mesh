use super::Layout;
use crate::asset::normalize;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

pub(super) type Point = [f64; 3];
pub(super) fn subtract(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] - b[i])
}
pub(super) fn scalar(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(super) fn norm(a: Point) -> f64 {
    scalar(a, a).sqrt()
}
fn unit(a: Point) -> Point {
    let n = norm(a).max(1e-12);
    a.map(|v| v / n)
}
pub(super) fn face([a, b, c]: [Point; 3]) -> Point {
    let ab = subtract(b, a);
    let ac = subtract(c, a);
    unit([
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ])
}

pub(super) struct Geometry {
    pub(super) positions: Vec<[f32; 3]>,
    pub(super) normals: Vec<[f32; 3]>,
}

impl Geometry {
    // Parameterization may duplicate a vertex at a seam. Compute the
    // angle-weighted normal for each resulting vertex independently.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Projection consumes finite, unit-bounds float32 points and normals"
    )]
    pub(super) fn new(layout: &Layout, cancel: &CancellationScope) -> Result<Self> {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        let mut world = Vec::with_capacity(layout.points.len());
        for (i, &[x, y, z]) in layout.points.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let p = [x, -z, y].map(f64::from);
            for a in 0..3 {
                low[a] = low[a].min(p[a]);
                high[a] = high[a].max(p[a]);
            }
            world.push(p);
        }
        let extent = subtract(high, low).into_iter().fold(0.0, f64::max);
        ensure!(extent > 1e-12, "Degenerate texture mesh");
        let factor = extent.recip();
        let center: Point = from_fn(|a| f64::midpoint(low[a] * factor, high[a] * factor));
        let mut sums = vec![[0.; 3]; world.len()];
        for (i, &triangle) in layout.faces.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let p = triangle.map(|v| world[v as usize]);
            let n = face(p);
            let edges: [Point; 3] = from_fn(|j| unit(subtract(p[(j + 1) % 3], p[j])));
            for j in 0..3 {
                let angle = (-scalar(edges[j], edges[(j + 2) % 3]))
                    .clamp(-1., 1.)
                    .acos();
                let total = &mut sums[triangle[j] as usize];
                for k in 0..3 {
                    total[k] += n[k] * angle;
                }
            }
        }
        let mut positions = Vec::with_capacity(world.len());
        let mut normals = Vec::with_capacity(world.len());
        for (i, (&p, &n)) in world.iter().zip(&sums).enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            positions.push(from_fn(|a| (p[a] * factor - center[a]) as f32));
            normals.push(unit(n).map(|v| v as f32));
        }
        Ok(Self { positions, normals })
    }

    pub(super) fn export_normals(&self) -> Vec<[f32; 3]> {
        self.normals
            .iter()
            .map(|&[x, y, z]| normalize([x, z, -y]))
            .collect()
    }
}
