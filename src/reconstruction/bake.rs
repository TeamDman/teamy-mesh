use super::atlas::Atlas;
use super::chart::Chart;
use super::nearest::Nearest;
use super::projection::Projection;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use image::Rgb;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

impl Atlas {
    #[expect(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "All five material channels are finite and clamped to byte range"
    )]
    pub(super) fn paint(&mut self, x: u32, y: u32, sample: [f32; 5]) {
        let [red, green, blue, metal, rough] =
            sample.map(|v| (v.clamp(0., 1.) * 255.).round() as u8);
        self.color.put_pixel(x, y, Rgb([red, green, blue]));
        self.packed.put_pixel(x, y, Rgb([255, rough, metal]));
    }

    pub(super) fn rasterize(
        &mut self,
        mesh: &Surface,
        projection: &Projection<'_>,
        charts: &[Chart],
        mut report: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<()> {
        let mut done = 0_usize;
        self.uv.resize(mesh.faces.len(), [[0.; 2]; 3]);
        for chart in charts {
            cancel.bail_if_cancelled()?;
            let mut distances = vec![f32::INFINITY; (chart.size[0] * chart.size[1]) as usize];
            for &id in &chart.faces {
                if done.is_multiple_of(128) {
                    cancel.bail_if_cancelled()?;
                }
                if done.is_multiple_of(512) {
                    report(done);
                }
                self.triangle(mesh, projection, chart, &mut distances, id, cancel)?;
                done += 1;
            }
        }
        report(done);
        Ok(())
    }

    #[expect(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "A padded chart is wholly inside its texture, at most 4096 square"
    )]
    fn triangle(
        &mut self,
        mesh: &Surface,
        projection: &Projection<'_>,
        chart: &Chart,
        distances: &mut [f32],
        id: usize,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let pixels = chart.planar(mesh, id).map(|p| chart.texel(p));
        let side = self.color.width() as f32;
        self.uv[id] = pixels.map(|p| p.map(|coord| (coord + 0.5) / side));
        let vertices = mesh.faces[id].map(|v| mesh.points[v as usize]);
        let triangle = pixels.map(|[x, y]| [x, y, 0.]);
        let range = |i: usize| {
            let start = pixels[0][i].min(pixels[1][i]).min(pixels[2][i]);
            let end = pixels[0][i].max(pixels[1][i]).max(pixels[2][i]);
            let low = (start.floor() as u32)
                .saturating_sub(1)
                .max(chart.corner[i]);
            let high = (end.ceil() as u32 + 1).min(chart.corner[i] + chart.size[i] - 1);
            low..=high
        };
        let columns = range(0);
        let tests = u64::try_from(columns.clone().count())? * u64::try_from(range(1).count())?;
        ensure!(
            tests <= self.texel_budget,
            "Texture projection exceeds its CPU work limit"
        );
        self.texel_budget -= tests;
        let [ox, oy] = chart.corner;
        for row in range(1) {
            if row.is_multiple_of(16) {
                cancel.bail_if_cancelled()?;
            }
            for col in columns.clone() {
                if col.is_multiple_of(512) {
                    cancel.bail_if_cancelled()?;
                }
                let index = ((row - oy) * chart.size[0] + (col - ox)) as usize;
                if distances[index] < 1e-8 {
                    continue;
                }
                let mut nearest = Nearest::default();
                nearest.project([col as f32, row as f32, 0.], [0, 1, 2], triangle);
                if nearest.distance2 >= distances[index] || nearest.distance2 > 2.1 {
                    continue;
                }
                distances[index] = nearest.distance2;
                let [a, b, c] = nearest.bary;
                let position =
                    from_fn(|i| a * vertices[0][i] + b * vertices[1][i] + c * vertices[2][i]);
                self.paint(col, row, projection.sample(position, cancel)?);
            }
        }
        Ok(())
    }
}
