//! Each triangle contributes one complex row to least squares conformal mapping.
//! Order vertices so the sine in the denominator is the largest of the three.
use std::array::from_fn;

pub(super) struct ConformalRow {
    pub ids: [usize; 3],
    pub factors: [[f64; 2]; 3],
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn edge(points: [[f64; 3]; 3], i: usize, j: usize) -> [f64; 3] {
    from_fn(|k| points[j][k] - points[i][k])
}

fn length(vector: [f64; 3]) -> f64 {
    dot(vector, vector).sqrt().max(1e-20)
}

impl ConformalRow {
    pub(super) fn new(vertices: &[[f64; 3]], mut ids: [usize; 3]) -> Self {
        let points = ids.map(|index| vertices[index]);
        let angles: [f64; 3] = from_fn(|i| {
            let first = edge(points, i, (i + 1) % 3);
            let second = edge(points, i, (i + 2) % 3);
            (dot(first, second) / (length(first) * length(second)))
                .clamp(-1., 1.)
                .acos()
        });
        if angles.iter().any(|&angle| angle <= 1e-12) {
            return Self::local(points, ids);
        }
        let sines = angles.map(f64::sin);
        let offset = if sines[1] > sines[0] && sines[1] > sines[2] {
            2
        } else {
            usize::from(sines[0] > sines[1] && sines[0] > sines[2])
        };
        ids.rotate_left(offset);
        let ratio = sines[(offset + 1) % 3] / sines[(offset + 2) % 3].max(1e-20);
        let real = ratio * angles[offset].cos();
        let imag = ratio * sines[offset];
        Self {
            ids,
            factors: [[real - 1., imag], [-real, -imag], [1., 0.]],
        }
    }

    fn local(points: [[f64; 3]; 3], ids: [usize; 3]) -> Self {
        let ab = edge(points, 0, 1);
        let ac = edge(points, 0, 2);
        let width = length(ab);
        let horizontal = dot(ab, ac) / width;
        let vertical = (dot(ac, ac) - horizontal.powi(2)).max(0.).sqrt();
        let denominator = (2. * (vertical * width).max(1e-20)).sqrt();
        let factors = [
            [width - horizontal, -vertical],
            [horizontal, vertical],
            [-width, 0.],
        ];
        Self {
            ids,
            factors: factors.map(|pair| pair.map(|v| v / denominator)),
        }
    }

    /// Add one Hermitian rank-one product to the normal equation operator.
    pub(super) fn accumulate(&self, x: &[[f64; 2]], out: &mut [[f64; 2]]) {
        let mut real = 0.;
        let mut imag = 0.;
        for (i, [a, b]) in self.ids.into_iter().zip(self.factors) {
            real += a * x[i][0] - b * x[i][1];
            imag += a * x[i][1] + b * x[i][0];
        }
        for (i, [a, b]) in self.ids.into_iter().zip(self.factors) {
            out[i][0] += a * real + b * imag;
            out[i][1] += a * imag - b * real;
        }
    }
}
