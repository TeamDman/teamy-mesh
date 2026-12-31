//! Conservative skyline packing. Each two-pixel column encloses the
//! projected span of every incident triangle plus a filtering gutter.
//! A quarter-turn swaps profiles without changing triangle orientation.
use super::chart::Chart;
use super::uv_layout::Coordinates;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use std::iter::once;
use teamy_cancellation::CancellationScope;

pub(super) const CELL: usize = 2;
type Span = [usize; 2];

pub(super) struct Profile {
    pub columns: Vec<Span>,
    pub rows: Vec<Span>,
}
impl Profile {
    #[expect(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "Chart pixels range from 1 through the validated side length"
    )]
    pub(super) fn measure(
        chart: &Chart,
        uv: &[Coordinates],
        budget: &mut usize,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let [width, height] = chart.size.map(|across| (across as usize).div_ceil(CELL));
        let mut columns = vec![[height, 0]; width];
        let mut rows = vec![[width, 0]; height];
        for (index, &face) in chart.faces.iter().enumerate() {
            if index.is_multiple_of(1024) {
                cancel.bail_if_cancelled()?;
            }
            let triangle = uv[face].map(|p| chart.texel(p));
            let [across, vertical]: [Span; 2] = from_fn(|i| {
                let [a, b, c] = triangle.map(|pt| pt[i]);
                [
                    (a.min(b).min(c) - 1.) as usize / CELL,
                    (a.max(b).max(c) + 1.) as usize / CELL + 1,
                ]
            });
            ensure!(
                across[1] <= width && vertical[1] <= height,
                "Unbounded atlas footprint"
            );
            spend(budget, across[1] - across[0] + vertical[1] - vertical[0])?;
            for pair in &mut columns[across[0]..across[1]] {
                *pair = [pair[0].min(vertical[0]), pair[1].max(vertical[1])];
            }
            for pair in &mut rows[vertical[0]..vertical[1]] {
                *pair = [pair[0].min(across[0]), pair[1].max(across[1])];
            }
        }
        Ok(Self { columns, rows })
    }
    fn turn(&self, n: usize) -> (Vec<Span>, usize) {
        let (v, h) = if n.is_multiple_of(2) {
            (&self.columns, self.rows.len())
        } else {
            (&self.rows, self.columns.len())
        };
        let mut spans = v.clone();
        if n == 1 || n == 2 {
            spans.reverse();
        }
        if n >= 2 {
            for [lo, hi] in &mut spans {
                [*lo, *hi] = [h - *hi, h - *lo];
            }
        }
        (spans, h)
    }
}
fn spend(budget: &mut usize, count: usize) -> Result<()> {
    ensure!(count <= *budget, "Atlas footprint work limit reached");
    *budget -= count;
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct Pose {
    pub turn: usize,
    pub x: usize,
    pub y: usize,
    pub size: [u32; 2],
}
impl Pose {
    #[expect(
        clippy::cast_precision_loss,
        reason = "All shelf coordinates are bounded by the validated atlas size"
    )]
    pub(super) fn rotate(self, point: [f32; 2], side: f32) -> [f32; 2] {
        let [u, v] = point.map(|c| c + 0.5);
        let [width, height] = self
            .size
            .map(|c| ((c as usize).div_ceil(CELL) * CELL) as f32);
        let [horizontal, vertical] = match self.turn {
            0 => [u, v],
            1 => [height - v, u],
            2 => [width - u, height - v],
            _ => [v, width - u],
        };
        [
            (self.x as f32 * 2. + horizontal) / side,
            (self.y as f32 * 2. + vertical) / side,
        ]
    }
}

pub(super) fn insert(
    profile: &Profile,
    size: [u32; 2],
    sky: &mut [usize],
    budget: &mut usize,
    cancel: &CancellationScope,
) -> Result<Option<Pose>> {
    let limit = sky.len();
    let mut best = None;
    let mut rank = [usize::MAX; 4];
    for turn in 0..4 {
        cancel.bail_if_cancelled()?;
        let (span, h) = profile.turn(turn);
        if span.len() > limit || h > limit {
            continue;
        }
        let max_x = limit - span.len();
        let jump = span.len().div_ceil(128);
        for x in (0..=max_x).step_by(jump).chain(once(max_x)) {
            let row = &sky[x..x + span.len()];
            spend(budget, row.len())?;
            let mut y = 0;
            let mut used = 0;
            let mut floor = 0;
            let mut above = 0;
            for (&level, &[lo, hi]) in row.iter().zip(&span) {
                if hi <= lo {
                    continue;
                }
                y = y.max(level.saturating_sub(lo));
                above += lo;
                floor += level;
                used += 1;
            }
            if y + h > limit || used == 0 {
                continue;
            }
            let gap = (above + used * y - floor) / used;
            let candidate = [2 * (y + h) + gap, y + h, gap, x];
            if candidate < rank {
                rank = candidate;
                best = Some(Pose { turn, x, y, size });
            }
        }
    }
    if let Some(pose) = best {
        for (i, [lo, hi]) in profile.turn(pose.turn).0.into_iter().enumerate() {
            if hi > lo {
                sky[pose.x + i] = pose.y + hi;
            }
        }
    }
    Ok(best)
}
