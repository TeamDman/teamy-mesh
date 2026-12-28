use super::surface::Surface;
use crate::asset::add;
use crate::asset::scale;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use std::mem;
use teamy_cancellation::CancellationScope;

/// Parity votes from three orthogonal rays give a winding-independent inside test.
/// Grid boundaries stay empty. A separable one-cell tent smooths the binary field.
#[derive(Debug)]
pub(super) struct Field {
    pub(super) side: usize,
    pub(super) origin: [f32; 3],
    pub(super) step: f32,
    pub(super) values: Vec<u8>,
}

fn edge(a: [f64; 3], b: [f64; 3], screen_x: f64, screen_y: f64) -> f64 {
    // Use exactly opposite arithmetic for both orientations of a shared edge.
    let determinant = |p: [f64; 3], q: [f64; 3]| {
        (q[0] - p[0]) * (screen_y - p[1]) - (q[1] - p[1]) * (screen_x - p[0])
    };
    if a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])).is_gt() {
        -determinant(b, a)
    } else {
        determinant(a, b)
    }
}
fn covers(a: [f64; 3], b: [f64; 3], distance: f64) -> bool {
    // Half-open edges count a shared projected diagonal exactly once.
    distance > 0.0
        || (distance == 0.0 && (b[1] > a[1] || (b[1].total_cmp(&a[1]).is_eq() && b[0] < a[0])))
}

impl Field {
    pub(super) fn from_surface(
        source: &Surface,
        resolution: u32,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            matches!(resolution, 64 | 128 | 256 | 512),
            "Unsupported reconstruction grid"
        );
        let [low, high] = source.bounds(cancel)?;
        let center = scale(add(low, high), 0.5);
        let span = sub(high, low).into_iter().fold(0_f32, f32::max);
        let extent = f32::from(u16::try_from(resolution)?);
        let step = span / extent;
        let origin = sub(center, [step * (extent + 4.) * 0.5; 3]);
        let side = usize::try_from(resolution)? + 5;
        let mut field = Self {
            side,
            origin,
            step,
            values: vec![0; side.pow(3)],
        };
        let mut projected = Vec::with_capacity(source.points.len());
        for (i, &p) in source.points.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let local = scale(sub(p, origin), step.recip());
            ensure!(
                local.into_iter().all(|v| v >= 1.5 && v <= extent + 2.5),
                "Unstable local coordinates"
            );
            projected.push(local.map(f64::from));
        }
        let mut budget = 0_u64;
        for (i, face) in source.faces.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                face.iter().all(|&index| (index as usize) < projected.len()),
                "Face refers to a missing position"
            );
            let vertices = face.map(|id| projected[id as usize]);
            for axis in 0..3 {
                field.crossings(vertices, axis, &mut budget, cancel)?;
            }
        }
        drop(projected);
        for axis in 0..3 {
            field.columns(axis, false, cancel)?;
        }
        let mut count = 0;
        for (i, value) in field.values.iter_mut().enumerate() {
            if i.is_multiple_of(65536) {
                cancel.bail_if_cancelled()?;
            }
            *value = if value.count_ones() >= 2 {
                count += 1;
                255
            } else {
                0
            };
        }
        ensure!(
            count > 0,
            "No closed region at the selected remesh resolution"
        );
        for axis in 0..3 {
            field.columns(axis, true, cancel)?;
        }
        Ok(field)
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Validated grid positions and barycentric depths stay in 0..517"
    )]
    fn crossings(
        &mut self,
        triangle: [[f64; 3]; 3],
        axis: usize,
        budget: &mut u64,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let [a, mut b, mut c] = triangle.map(|p| [p[(axis + 1) % 3], p[(axis + 2) % 3], p[axis]]);
        let mut area = edge(a, b, c[0], c[1]);
        if area.abs() <= 1e-14 {
            return Ok(());
        }
        if area < 0.0 {
            mem::swap(&mut b, &mut c);
            area = -area;
        }
        let span = |i: usize| {
            (
                a[i].min(b[i]).min(c[i]).ceil() as u16,
                a[i].max(b[i]).max(c[i]).floor() as u16,
            )
        };
        let (u0, u1) = span(0);
        let (v0, v1) = span(1);
        if u0 > u1 || v0 > v1 {
            return Ok(());
        }
        let pixels = u64::from(u1 - u0 + 1) * u64::from(v1 - v0 + 1);
        *budget += pixels;
        ensure!(
            *budget <= 800_000_000,
            "Surface projection exceeds the CPU safety limit"
        );
        let stride = [self.side * self.side, self.side, 1];
        for u in u0..=u1 {
            if pixels > 65536 && u % 32 == 0 {
                cancel.bail_if_cancelled()?;
            }
            for v in v0..=v1 {
                let screen_x = f64::from(u);
                let screen_y = f64::from(v);
                let first = edge(b, c, screen_x, screen_y);
                let second = edge(c, a, screen_x, screen_y);
                let third = edge(a, b, screen_x, screen_y);
                if !(covers(b, c, first) && covers(c, a, second) && covers(a, b, third)) {
                    continue;
                }
                let depth = (a[2] * first + b[2] * second + c[2] * third) / area;
                let depth_index = (depth.floor() as usize).min(self.side - 2) + 1;
                let id = usize::from(u) * stride[(axis + 1) % 3]
                    + usize::from(v) * stride[(axis + 2) % 3]
                    + depth_index * stride[axis];
                self.values[id] ^= 1 << axis;
            }
        }
        Ok(())
    }

    fn columns(&mut self, axis: usize, smooth: bool, cancel: &CancellationScope) -> Result<()> {
        let n = self.side;
        let stride = [n * n, n, 1];
        let step = stride[axis];
        let mask = 1 << axis;
        for u in 0..n {
            cancel.bail_if_cancelled()?;
            for v in 0..n {
                let base = u * stride[(axis + 1) % 3] + v * stride[(axis + 2) % 3];
                if smooth {
                    let mut prev = 0;
                    for depth_index in 1..n - 1 {
                        let i = base + depth_index * step;
                        let value = u16::from(self.values[i]);
                        self.values[i] = u8::try_from(
                            (prev + 2 * value + u16::from(self.values[i + step]) + 2) / 4,
                        )?;
                        prev = value;
                    }
                } else {
                    let mut parity = 0;
                    for depth_index in 0..n {
                        let value = &mut self.values[base + depth_index * step];
                        parity ^= *value & mask;
                        *value = (*value & !mask) | parity;
                    }
                    if parity != 0 {
                        // An unmatched crossing indicates an open sheet. Let the other axes decide.
                        for depth_index in 0..n {
                            self.values[base + depth_index * step] &= !mask;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
