//! Choose a compact orientation and equalize texel density by surface area.
//! The packed layout keeps its original triangle order and shared chart IDs.
use super::chart::Chart;
use super::surface::Surface;
use super::uv_patch::UvPatch;
use super::uv_validation::simple;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use std::f64::consts::FRAC_PI_2;
use teamy_cancellation::CancellationScope;

pub(super) type Coordinates = [[f32; 2]; 3];

fn rotate([u, v]: [f64; 2], [sin, cos]: [f64; 2]) -> [f64; 2] {
    [u * cos - v * sin, u * sin + v * cos]
}

impl UvPatch {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "PCA and conformal fitting use f64. All f32 UVs are rechecked before packing."
    )]
    pub(super) fn layout(
        &self,
        budget: &mut usize,
        cancel: &CancellationScope,
    ) -> Result<Option<Vec<Coordinates>>> {
        if !self.metrics.accept(self.faces.len()) {
            return Ok(None);
        }
        let scale = (self.metrics.area / self.metrics.projected).sqrt();
        let mut best_area = f64::INFINITY;
        let mut best_angle = [0., 1.];
        for i in 0..16 {
            cancel.bail_if_cancelled()?;
            let (sin, cos) = (f64::from(i) * FRAC_PI_2 / 16.).sin_cos();
            let mut low = [f64::INFINITY; 2];
            let mut high = [f64::NEG_INFINITY; 2];
            for &uv in &self.uv {
                let point = rotate(uv, [sin, cos]);
                for k in 0..2 {
                    low[k] = low[k].min(point[k]);
                    high[k] = high[k].max(point[k]);
                }
            }
            let width = high[0] - low[0];
            let height = high[1] - low[1];
            let area = width * height;
            if area < best_area {
                best_area = area;
                best_angle = if width >= height {
                    [sin, cos]
                } else {
                    [cos, -sin]
                };
            }
        }
        let origin = self.uv[0];
        let mut flat = Vec::with_capacity(self.uv.len());
        for (index, point) in self.uv.iter().enumerate() {
            if index.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let relative = from_fn(|i| point[i] - origin[i]);
            let [u, mut v] = rotate(relative, best_angle);
            if self.metrics.negative > 0 {
                v = -v;
            }
            flat.push([(u * scale) as f32, (v * scale) as f32]);
        }
        let triangles: Vec<_> = self.faces.iter().map(|f| f.map(|id| flat[id])).collect();
        Ok(simple(&triangles, budget, cancel)?.then_some(triangles))
    }
}

impl Chart {
    pub(super) fn region(
        ids: Vec<usize>,
        points: Vec<Coordinates>,
        output: &mut [Coordinates],
    ) -> Self {
        let mut low = [f32::INFINITY; 2];
        let mut high = [f32::NEG_INFINITY; 2];
        for (&face, triangle) in ids.iter().zip(points) {
            for point in triangle {
                for k in 0..2 {
                    low[k] = low[k].min(point[k]);
                    high[k] = high[k].max(point[k]);
                }
            }
            output[face] = triangle;
        }
        // Explicit coordinates are already projected. Only the axis-aligned
        // bounding box goes through the same shelf packer as planar charts.
        Self {
            faces: ids,
            axes: [0, 1],
            low,
            high,
            corner: [0; 2],
            size: [0; 2],
        }
    }

    pub(super) fn place(
        &self,
        output: &mut [Coordinates],
        side: f32,
        budget: &mut usize,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let mut packed = Vec::with_capacity(self.faces.len());
        for (i, &face) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            output[face] = output[face].map(|uv| self.texel(uv).map(|c| (c + 0.5) / side));
            packed.push(output[face]);
        }
        ensure!(
            simple(&packed, budget, cancel)?,
            "Packed PEC chart folded. Increase texture resolution or try the standard atlas"
        );
        Ok(())
    }
}

/// Subdivide a folded patch at its longest centroid extent. No face is
/// dropped or duplicated, even when all centroids are coincident.
pub(super) fn split(
    mesh: &Surface,
    mut ids: Vec<usize>,
    cancel: &CancellationScope,
) -> Result<[Vec<usize>; 2]> {
    ensure!(ids.len() >= 2, "Degenerate chart cannot be parameterized");
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    let center = |id: usize, k: usize| {
        mesh.faces[id]
            .map(|v| mesh.points[v as usize][k])
            .into_iter()
            .sum::<f32>()
    };
    for (i, &id) in ids.iter().enumerate() {
        if i.is_multiple_of(2048) {
            cancel.bail_if_cancelled()?;
        }
        for k in 0..3 {
            let c = center(id, k);
            low[k] = low[k].min(c);
            high[k] = high[k].max(c);
        }
    }
    let dim = (1..3).fold(0, |a, b| {
        if high[b] - low[b] > high[a] - low[a] {
            b
        } else {
            a
        }
    });
    let middle = ids.len() / 2;
    let _ = ids.select_nth_unstable_by(middle, |&a, &b| {
        center(a, dim).total_cmp(&center(b, dim)).then(a.cmp(&b))
    });
    let mut other = ids.split_off(middle);
    ids.sort_unstable();
    other.sort_unstable();
    Ok([ids, other])
}
