use super::CameraReport;
use super::Color;
use super::VIEW;
use crate::asset::dot;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

pub(super) struct Projection<'a> {
    positions: &'a [[f32; 3]],
    camera: [f32; 12],
    confidence: Vec<f32>,
    channels: Vec<Color>,
    pub(super) report: CameraReport,
}

fn length(v: [f32; 3]) -> f32 {
    dot(v, v).sqrt()
}

pub(super) fn p95(mut values: Vec<f32>) -> f32 {
    if values.is_empty() {
        return 0.;
    }
    let last = (values.len() - 1) * 19;
    let i = last / 20;
    let t = f32::from(u8::try_from(last % 20).unwrap_or_default()) / 20.;
    let (_, q, tail) = values.select_nth_unstable_by(i, f32::total_cmp);
    let lower = *q;
    let upper = tail.iter().copied().min_by(f32::total_cmp).unwrap_or(lower);
    lower + (upper - lower) * t
}

impl<'a> Projection<'a> {
    pub(super) fn new(
        positions: &'a [[f32; 3]],
        camera: [f32; 12],
        confidence: Vec<f32>,
        channels: Vec<Color>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut spacing = Vec::with_capacity(2 * VIEW * VIEW);
        let mut seen = false;
        for (i, &p) in positions.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if length(p) <= 1e-6 {
                continue;
            }
            seen = true;
            for delta in [1, VIEW] {
                if (delta == 1 && i % VIEW == VIEW - 1) || i + delta >= positions.len() {
                    continue;
                }
                let q = positions[i + delta];
                let d = length(sub(p, q));
                if length(q) > 1e-6 && d < 0.05 {
                    spacing.push(d);
                }
            }
        }
        ensure!(seen, "Camera has no visible surface");
        let report = CameraReport {
            visibility_tolerance: (p95(spacing) * 2.).max(0.002),
            ..CameraReport::default()
        };
        Ok(Self {
            positions,
            camera,
            confidence,
            channels,
            report,
        })
    }

    // align_corners=false, bilinear grid sampling with zero outside the view.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Only in-frame indices in the 512 square can be read"
    )]
    pub(super) fn sample(&mut self, point: [f32; 3]) -> Option<(Color, f32)> {
        let project = |k| -> f32 {
            let matrix = &self.camera;
            point[2].mul_add(
                matrix[k + 2],
                point[1].mul_add(matrix[k + 1], point[0] * matrix[k]),
            ) + matrix[k + 3]
        };
        let x = project(0) * 2.;
        let y = project(4) * -2.;
        if x.abs() > 1. || y.abs() > 1. {
            self.report.outside_camera += 1;
            return None;
        }
        let pixel_x = (x + 1.) * 256. - 0.5;
        let pixel_y = (y + 1.) * 256. - 0.5;
        let left = pixel_x.floor();
        let top = pixel_y.floor();
        let ax = left as i16;
        let by = top as i16;
        let mut measured = [0.; 3];
        let mut weight = 0.;
        let mut indices = [(0, 0.); 4];
        for (n, (cx, cy, factor)) in [
            (ax, by, (left + 1. - pixel_x) * (top + 1. - pixel_y)),
            (ax + 1, by, (pixel_x - left) * (top + 1. - pixel_y)),
            (ax, by + 1, (left + 1. - pixel_x) * (pixel_y - top)),
            (ax + 1, by + 1, (pixel_x - left) * (pixel_y - top)),
        ]
        .into_iter()
        .enumerate()
        {
            if !(0..512).contains(&cx) || !(0..512).contains(&cy) {
                continue;
            }
            let i = cy as usize * VIEW + cx as usize;
            indices[n] = (i, factor);
            for (value, &pos) in measured.iter_mut().zip(&self.positions[i]) {
                *value = factor.mul_add(pos, *value);
            }
            weight = factor.mul_add(self.confidence[i], weight);
        }
        if length(measured) <= 1e-6 {
            return None;
        }
        if length(sub(point, measured)) > self.report.visibility_tolerance {
            self.report.position_mismatch += 1;
            return None;
        }
        if weight <= 0. {
            return None;
        }
        self.report.accepted += 1;
        let mut color = [0.; 5];
        for (i, factor) in indices {
            for (value, &channel) in color.iter_mut().zip(&self.channels[i]) {
                *value = factor.mul_add(channel, *value);
            }
        }
        Some((color, weight))
    }
}
