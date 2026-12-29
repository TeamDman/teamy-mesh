use super::AssemblySession;
use super::dual::Dual;
use super::surface::Surface;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use std::collections::VecDeque;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

/// A one-cell offset shell. Border-connected space is the exterior.
/// A second distance pass retracts the offset by half a cell.
pub(super) struct Closing {
    pub(super) values: Vec<f32>,
    pub(super) axis: Vec<f32>,
    pub(super) resolution: f32,
    pub(super) scale: f32,
    pub(super) pitch: f32,
    pub(super) device_order: bool,
}

impl Closing {
    fn dimensions(resolution: u32) -> Result<(u16, f32, f32)> {
        ensure!(
            matches!(resolution, 64 | 128 | 256 | 512),
            "Unsupported distance grid"
        );
        let n = u16::try_from(resolution)?;
        let resolution = f32::from(n);
        let scale = (resolution + 3.) / resolution;
        Ok((n, resolution, scale))
    }

    pub(super) fn pitch_for(resolution: u32) -> Result<f32> {
        let (_, resolution, scale) = Self::dimensions(resolution)?;
        Ok(scale / resolution)
    }

    pub(super) fn new(resolution: u32) -> Result<Self> {
        let (n, resolution, scale) = Self::dimensions(resolution)?;
        let axis: Vec<_> = (0..=n)
            .map(|c| (f32::from(c) / resolution - 0.5) * scale)
            .collect();
        let count = axis.len().pow(3);
        let mut values = Vec::new();
        values.try_reserve_exact(count)?;
        values.resize(count, 0.);
        Ok(Self {
            values,
            axis,
            resolution,
            scale,
            pitch: scale / resolution,
            device_order: false,
        })
    }

    pub(super) fn contour(&self, cancel: &CancellationScope) -> Result<Surface> {
        let size = self.axis.len();
        let sample = |i: usize| self.values[i];
        let world = |point: [f32; 3]| point.map(|v| (v / self.resolution - 0.5) * self.scale);
        if self.device_order {
            Dual::device(size, |_| true, sample, world, cancel)
        } else {
            Dual::extract(size, |_| true, sample, world, cancel)
        }
    }

    pub(super) fn surface(&self, cancel: &CancellationScope) -> Result<Surface> {
        let mut output = self.contour(cancel)?;
        output.separate_sheets(cancel)?;
        Ok(output)
    }

    pub(super) fn from_surface(
        source: &Surface,
        index: &AssemblySession,
        resolution: u32,
        mut progress: impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let mut grid = Self::new(resolution)?;
        grid.distances(source, index, false, &mut progress, cancel)?;
        progress(&mut Progress::default(), "Filling the offset shell");
        grid.fill(cancel)?;
        progress(&mut Progress::default(), "Contouring the offset shell");
        let offset = grid.contour(cancel)?;
        let temporary = AssemblySession::for_mesh(&offset, |_| {}, cancel)?;
        grid.distances(&offset, &temporary, true, &mut progress, cancel)?;
        Ok(grid)
    }

    pub(super) fn distances(
        &mut self,
        source: &Surface,
        index: &AssemblySession,
        erode: bool,
        mut progress: impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<()> {
        let n = self.axis.len();
        let mut stage = Progress {
            items_total: Some(u64::try_from(self.values.len())?),
            eta_basis: EtaBasis::Unavailable,
            ..Progress::default()
        };
        let name = if erode {
            "Eroding the offset shell"
        } else {
            "Sampling surface distances"
        };
        progress(&mut stage, name);
        let mut last = Instant::now();
        let blocks = (0..n).step_by(8);
        for x in blocks.clone() {
            for y in blocks.clone() {
                for z in blocks.clone() {
                    cancel.bail_if_cancelled()?;
                    stage.items_done +=
                        u64::try_from(self.block(source, index, [x, y, z], erode, cancel)?)?;
                }
                if last.elapsed() >= Duration::from_millis(310) {
                    progress(&mut stage, name);
                    last = Instant::now();
                }
            }
        }
        progress(&mut stage, name);
        cancel.bail_if_cancelled()?;
        Ok(())
    }

    fn block(
        &mut self,
        source: &Surface,
        index: &AssemblySession,
        low: [usize; 3],
        erode: bool,
        cancel: &CancellationScope,
    ) -> Result<usize> {
        let n = self.axis.len();
        let high = low.map(|i| (i + 8).min(n));
        let center = from_fn(|i| f32::midpoint(self.axis[low[i]], self.axis[high[i] - 1]));
        // The farthest of 8³ grid corners lies at most 3.5*sqrt(3)
        // cells from the block center. A distance above 8.5 cells puts
        // every corner beyond the two-cell interpolation band.
        // Use the complete surface here even in the eight-centroid mode.
        // Only a true point-to-mesh bound can reject an entire block.
        let close = index.all_distance2(source, center, (9. * self.pitch).powi(2), cancel)?
            < (8.5 * self.pitch).powi(2);
        let far = 2. * self.pitch;
        let mut count = 0;
        for x in low[0]..high[0] {
            for y in low[1]..high[1] {
                for z in low[2]..high[2] {
                    let p = (x * n + y) * n + z;
                    let d = if close {
                        let at = [self.axis[x], self.axis[y], self.axis[z]];
                        index
                            .capped_distance2(source, at, far * far, cancel)?
                            .sqrt()
                    } else {
                        far
                    };
                    self.values[p] = if erode {
                        let signed = if self.values[p] < 0. { -d } else { d };
                        let value = signed + self.pitch * 0.5;
                        if value == 0. {
                            1e-6 * self.pitch
                        } else {
                            value
                        }
                    } else {
                        d
                    };
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    fn fill(&mut self, cancel: &CancellationScope) -> Result<()> {
        let n = self.axis.len();
        let plane = n * n;
        let mut queue = VecDeque::new();
        // Unsigned distances are nonnegative. A negative sign bit
        // marks an exterior sample during the six-neighbor flood.
        let pitch = self.pitch;
        let add = |i: usize,
                   values: &mut [f32],
                   queue: &mut VecDeque<u32>,
                   boundary: bool|
         -> Result<()> {
            if values[i].is_sign_positive() && (boundary || values[i] >= pitch) {
                values[i] = -values[i];
                queue.push_back(u32::try_from(i)?);
            }
            Ok(())
        };
        for first in 0..n {
            cancel.bail_if_cancelled()?;
            for second in 0..n {
                for edge in [0, n - 1] {
                    for p in [
                        (first * n + second) * n + edge,
                        (first * n + edge) * n + second,
                        (edge * n + first) * n + second,
                    ] {
                        add(p, &mut self.values, &mut queue, true)?;
                    }
                }
            }
        }
        let mut visited = 0_usize;
        while let Some(key) = queue.pop_front() {
            if visited.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            visited += 1;
            let index = key as usize;
            for stride in [1, n, plane] {
                let coordinate = index / stride % n;
                if coordinate > 0 {
                    add(index - stride, &mut self.values, &mut queue, false)?;
                }
                if coordinate + 1 < n {
                    add(index + stride, &mut self.values, &mut queue, false)?;
                }
            }
        }
        for (i, x) in self.values.iter_mut().enumerate() {
            if i.is_multiple_of(65536) {
                cancel.bail_if_cancelled()?;
            }
            let magnitude = (x.abs() - pitch).abs().max(1e-6 * pitch);
            *x = if x.is_sign_negative() {
                magnitude
            } else {
                -magnitude
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    fn solid_patch(grid: &mut Closing, gap: bool) {
        let n = grid.axis.len();
        grid.values.fill(grid.pitch * 2.);
        for x in 28..=36 {
            for y in 28..=36 {
                for z in 28..=36 {
                    if [x, y, z].into_iter().any(|v| v == 28 || v == 36)
                        && !(gap && (x, y, z) == (28, 32, 32))
                    {
                        grid.values[(x * n + y) * n + z] = 0.;
                    }
                }
            }
        }
    }

    #[test]
    fn exterior_reaches_an_open_cavity_but_cannot_cross_a_wall() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut grid = Closing::new(64)?;
            for gap in [false, true] {
                solid_patch(&mut grid, gap);
                grid.fill(&scope)?;
                assert_eq!(grid.values[(32 * 65 + 32) * 65 + 32] > 0., gap);
                assert!(grid.values[(36 * 65 + 32) * 65 + 32] < 0.);
                assert!(grid.values[0] > 0.);
            }
            Ok(())
        })
    }

    fn tetrahedron() -> Surface {
        Surface {
            points: vec![
                [-0.4; 3],
                [0.4, -0.4, -0.4],
                [-0.4, 0.4, -0.4],
                [-0.4, -0.4, 0.4],
            ],
            faces: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        }
    }

    #[test]
    fn distance_culling_preserves_every_value_in_the_interpolation_band() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let source = tetrahedron();
            let index = AssemblySession::for_mesh(&source, |_| {}, &scope)?;
            let mut grid = Closing::new(64)?;
            let mut count = 0;
            grid.distances(&source, &index, false, |p, _| count = p.items_done, &scope)?;
            assert_eq!(count, 65 * 65 * 65);
            for (i, &sample) in grid.values.iter().enumerate() {
                let point = [i / (65 * 65), i / 65 % 65, i % 65].map(|j| grid.axis[j]);
                let brute = index
                    .distance2(&source, point, &scope)?
                    .sqrt()
                    .min(2. * grid.pitch);
                assert!((brute - sample).abs() < 1e-7);
            }
            Ok(())
        })
    }

    #[test]
    fn cancelling_the_second_distance_pass_stops_reconstruction() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let source = tetrahedron();
            let index = AssemblySession::for_mesh(&source, |_| {}, &scope)?;
            let mut seen = false;
            let result = Closing::from_surface(
                &source,
                &index,
                64,
                |_, name| {
                    if name == "Eroding the offset shell" {
                        seen = true;
                        scope.request_cancel("Cancel erosion");
                    }
                },
                &scope,
            );
            assert!(seen);
            assert!(result.is_err());
            Ok(())
        })
    }
}
