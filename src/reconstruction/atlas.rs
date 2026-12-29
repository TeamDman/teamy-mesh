use super::UvReport;
use super::chart::Chart;
use super::projection::Projection;
use super::surface::Surface;
use crate::asset::dot;
use crate::asset::sub;
use crate::sdk::UvMode;
use eyre::Result;
use eyre::ensure;
use image::RgbImage;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

/// Connected projection charts share texels along internal edges. Per-face islands provide a bounded fallback.
/// Sampling uses texel centers. A one-texel gutter is extended where space permits.
pub(super) struct Atlas {
    pub(super) charts: usize,
    pub(super) report: Option<UvReport>,
    pub(super) texel_budget: u64,
    pub(super) uv: Vec<[[f32; 2]; 3]>,
    pub(super) color: RgbImage,
    pub(super) packed: RgbImage,
}
impl Atlas {
    pub(super) fn bake(
        mesh: &Surface,
        projection: &Projection<'_>,
        size: u32,
        mode: UvMode,
        mut report: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let count = u32::try_from(mesh.faces.len())?;
        let width = count.isqrt() + u32::from(count.isqrt().pow(2) != count);
        ensure!(
            width <= size / 2,
            "The reduced mesh needs a larger texture. Increase --texture or lower --triangles"
        );
        if mode == UvMode::Pec {
            return Self::pec(mesh, projection, size, report, cancel);
        }
        let mut atlas = Self {
            report: None,
            charts: mesh.faces.len(),
            texel_budget: 32_000_000 + u64::from(size).pow(2) * 128,
            uv: Vec::with_capacity(mesh.faces.len()),
            color: RgbImage::new(size, size),
            packed: RgbImage::new(size, size),
        };
        if let Some(mut charts) = Chart::partition(mesh, cancel)?
            && Chart::pack(&mut charts, size, cancel)?
        {
            atlas.charts = charts.len();
            atlas.rasterize(mesh, projection, &charts, report, cancel)?;
            return Ok(atlas);
        }
        for (i, face) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(32) {
                cancel.bail_if_cancelled()?;
            }
            if i.is_multiple_of(512) {
                report(i);
            }
            let points = face.map(|id| mesh.points[id as usize]);
            let index = u32::try_from(i)?;
            let range = |k: u32| [k * size / width, (k + 1) * size / width];
            let bounds = [range(index % width), range(index / width)];
            atlas.island(bounds, points, projection, cancel)?;
        }
        report(mesh.faces.len());
        Ok(atlas)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Texture dimensions are <=4096 and material values are clamped to byte range"
    )]
    fn island(
        &mut self,
        [[x0, x1], [y0, y1]]: [[u32; 2]; 2],
        points: [[f32; 3]; 3],
        projection: &Projection<'_>,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let cell = |start: u32, end: u32| {
            let border = u32::from(end - start >= 5);
            [
                (start + border) as f32,
                (end - start - 2 * border - 1) as f32,
            ]
        };
        let [x, dx] = cell(x0, x1);
        let [y, dy] = cell(y0, y1);
        let side = self.color.width() as f32;
        let uv = |u: f32, v: f32| [(u + 0.5) / side, (v + 0.5) / side];
        let mut coords = [uv(x, y), uv(x + dx, y), uv(x, y + dy)];
        let edge_len = |i: usize| {
            let edge = sub(points[(i + 1) % 3], points[(i + 2) % 3]);
            dot(edge, edge)
        };
        let start = (1..3).fold(0, |j, i| if edge_len(i) > edge_len(j) { i } else { j });
        coords.rotate_right(start);
        self.uv.push(coords);
        let origin = points[start];
        let ab = sub(points[(start + 1) % 3], origin);
        let ac = sub(points[(start + 2) % 3], origin);
        for row in y0..y1 {
            if (row - y0) % 8 == 0 {
                cancel.bail_if_cancelled()?;
            }
            for col in x0..x1 {
                if (col - x0) % 256 == 0 {
                    cancel.bail_if_cancelled()?;
                }
                let mut u = ((col as f32 - x) / dx).clamp(0., 1.);
                let mut v = ((row as f32 - y) / dy).clamp(0., 1.);
                let excess = (u + v - 1.).max(0.) * 0.5;
                u -= excess;
                v -= excess;
                let position = from_fn(|i| origin[i] + u * ab[i] + v * ac[i]);
                self.paint(col, row, projection.sample(position, cancel)?);
            }
        }
        Ok(())
    }
}
