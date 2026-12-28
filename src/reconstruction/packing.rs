use super::chart::Chart;
use eyre::Result;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

impl Chart {
    fn span(&self, index: usize) -> f32 {
        self.high[index] - self.low[index]
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "The density search starts at zero and clamps dimensions before packing"
    )]
    fn fit(charts: &mut [Self], size: u32, density: f32) -> bool {
        let mut shelves: Vec<[u32; 3]> = Vec::new();
        let mut end = 0;
        for chart in charts {
            let [width, height] = from_fn(|i| {
                ((chart.span(i) * density).ceil() as u32)
                    .max(1)
                    .saturating_add(3)
            });
            if width > size || height > size {
                return false;
            }
            chart.size = [width, height];
            if let Some(shelf) = shelves
                .iter_mut()
                .rev()
                .find(|row| row[0] + width <= size && height <= row[2])
            {
                chart.corner = [shelf[0], shelf[1]];
                shelf[0] += width;
            } else {
                if end + height > size {
                    return false;
                }
                chart.corner = [0, end];
                shelves.push([width, end, height]);
                end += height;
            }
        }
        true
    }
    pub(super) fn pack(charts: &mut [Self], size: u32, cancel: &CancellationScope) -> Result<bool> {
        charts.sort_by(|a, b| {
            b.span(1)
                .total_cmp(&a.span(1))
                .then(b.span(0).total_cmp(&a.span(0)))
        });
        let mut low = 0.;
        let mut high = f32::from(u16::try_from(size)?)
            / charts
                .iter()
                .map(|c| c.span(0).max(c.span(1)))
                .fold(0_f32, f32::max);
        if !high.is_finite() {
            return Ok(false);
        }
        for _ in 0..12 {
            cancel.bail_if_cancelled()?;
            let candidate = f32::midpoint(low, high);
            if Self::fit(charts, size, candidate) {
                low = candidate;
            } else {
                high = candidate;
            }
        }
        Ok(low > 0. && Self::fit(charts, size, low))
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Texture coordinates are bounded by 4096"
    )]
    pub(super) fn texel(&self, point: [f32; 2]) -> [f32; 2] {
        from_fn(|i| {
            self.corner[i] as f32
                + 1.
                + ((point[i] - self.low[i]) / self.span(i)) * (self.size[i] - 3) as f32
        })
    }
}
