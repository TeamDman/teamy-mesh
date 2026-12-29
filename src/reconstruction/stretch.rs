//! Area-normalized surface stretch of a UV layout.
use eyre::Result;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

#[derive(Default)]
pub(super) struct Stretch {
    pub rms: f64,
    pub peak: f64,
    pub area: f64,
    pub projected: f64,
    pub negative: usize,
    pub zero: usize,
}

pub(super) fn area(vertices: [[f64; 3]; 3]) -> f64 {
    let diff = |i: usize, k: usize| vertices[i][k] - vertices[0][k];
    let norm: f64 = (0..3)
        .map(|axis| {
            let next = (axis + 1) % 3;
            let last = (axis + 2) % 3;
            (diff(1, next) * diff(2, last) - diff(2, next) * diff(1, last)).powi(2)
        })
        .sum();
    norm.sqrt() * 0.5
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Stretch {
    pub(super) fn measure(
        points: &[[f64; 3]],
        uv: &[[f64; 2]],
        faces: &[[usize; 3]],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut metrics = Self::default();
        for (i, triangle) in faces.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let xyz = triangle.map(|id| points[id]);
            let tex = triangle.map(|id| uv[id]);
            let signed = 0.5
                * ((tex[1][0] - tex[0][0]) * (tex[2][1] - tex[0][1])
                    - (tex[1][1] - tex[0][1]) * (tex[2][0] - tex[0][0]));
            metrics.negative += usize::from(signed < -1e-12);
            metrics.zero += usize::from(signed.abs() < 1e-12);
            let spatial = area(xyz);
            if spatial <= 1e-12 || signed.abs() <= 1e-12 {
                continue;
            }
            let derivative = |dim: usize| {
                let [a, b, c] = tex.map(|p| p[dim]);
                from_fn(|k| {
                    (xyz[0][k] * (b - c) + xyz[1][k] * (c - a) + xyz[2][k] * (a - b))
                        / (2. * signed.abs())
                })
            };
            let horizontal = derivative(1);
            let vertical = derivative(0);
            let xx = dot(horizontal, horizontal);
            let xy = dot(horizontal, vertical);
            let yy = dot(vertical, vertical);
            let mean = f64::midpoint(xx, yy);
            let largest = mean + ((xx - yy).powi(2) + 4. * xy.powi(2)).sqrt() * 0.5;
            metrics.rms += spatial * mean;
            metrics.peak = metrics.peak.max(largest);
            metrics.area += spatial;
            metrics.projected += signed.abs();
        }
        if metrics.area > 0. {
            let normalization = (metrics.projected / metrics.area).sqrt();
            metrics.rms = (metrics.rms / metrics.area).sqrt() * normalization;
            metrics.peak = metrics.peak.sqrt() * normalization;
        } else {
            metrics.rms = f64::INFINITY;
            metrics.peak = f64::INFINITY;
        }
        Ok(metrics)
    }

    pub(super) fn accept(&self, count: usize) -> bool {
        self.zero == 0
            && (self.negative == 0 || self.negative == count)
            && self.area > 0.
            && (count <= 5 || (self.rms <= 1.5 && self.peak <= 2.))
    }
}
