//! Adaptive signs for bounded binary coordinates. Near zero, use error-free
//! two-sums and FMA product residuals to expand each determinant into a sum
//! of non-overlapping numbers, least significant first. Inputs are finite
//! with nonzero magnitudes in [1e-30, 1e8]. Products contain at most five
//! factors, so no residual can overflow or underflow a binary64 value.
use std::array::from_fn;
use std::cmp::Ordering;

type Point = [f64; 3];

#[derive(Default)]
struct Expansion(Vec<f64>);

impl Expansion {
    fn difference(left: f64, right: f64) -> Self {
        let mut result = Self::default();
        result.add(left);
        result.add(-right);
        result
    }

    fn add(&mut self, mut high: f64) {
        let mut keep = 0;
        for i in 0..self.0.len() {
            let part = self.0[i];
            let sum = high + part;
            let virtual_part = sum - high;
            let low = (high - (sum - virtual_part)) + (part - virtual_part);
            if low != 0. {
                self.0[keep] = low;
                keep += 1;
            }
            high = sum;
        }
        self.0.truncate(keep);
        if high != 0. {
            self.0.push(high);
        }
    }

    fn accumulate(&mut self, a: &Self, b: &Self, subtract: bool) {
        for &left in &a.0 {
            let signed = if subtract { -left } else { left };
            for &right in &b.0 {
                let product = signed * right;
                let error = signed.mul_add(right, -product);
                self.add(error);
                self.add(product);
            }
        }
    }

    fn sign(&self) -> Ordering {
        self.0.last().map_or(Ordering::Equal, |v| v.total_cmp(&0.0))
    }

    fn vector(at: Point, origin: Point) -> [Self; 3] {
        from_fn(|i| Self::difference(at[i], origin[i]))
    }

    fn norm(vector: &[Self; 3]) -> Self {
        let mut sum = Self::default();
        for value in vector {
            sum.accumulate(value, value, false);
        }
        sum
    }

    fn determinant(a: &[Self; 3], b: &[Self; 3], c: &[Self; 3]) -> Self {
        let mut value = Self::default();
        for (axis, component) in a.iter().enumerate() {
            let next = (axis + 1) % 3;
            let last = (axis + 2) % 3;
            let mut minor = Self::default();
            minor.accumulate(&b[next], &c[last], false);
            minor.accumulate(&b[last], &c[next], true);
            value.accumulate(component, &minor, false);
        }
        value
    }
}

fn exact_sphere(points: [Point; 4], query: Point) -> Ordering {
    let vectors = points.map(|p| Expansion::vector(p, query));
    let mut result = Expansion::default();
    for i in 0..4 {
        let minor = Expansion::determinant(
            &vectors[(i + 1) % 4],
            &vectors[(i + 2) % 4],
            &vectors[(i + 3) % 4],
        );
        let height = Expansion::norm(&vectors[i]);
        result.accumulate(&height, &minor, i % 2 == 0);
    }
    result.sign()
}

fn det(a: Point, b: Point, c: Point) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

fn size(v: Point) -> f64 {
    v[0].abs().max(v[1].abs()).max(v[2].abs())
}

#[expect(
    clippy::many_single_char_names,
    reason = "The four points and their three translated determinant rows"
)]
pub(super) fn orientation([a, b, c, d]: [Point; 4]) -> Ordering {
    let [u, v, w] = [a, b, c].map(|p| from_fn(|i| p[i] - d[i]));
    let approx = det(u, v, w);
    let limit = 256. * f64::EPSILON * size(u) * size(v) * size(w);
    if approx.abs() > limit {
        return approx.total_cmp(&0.);
    }
    let [x, y, z] = [a, b, c].map(|p| Expansion::vector(p, d));
    Expansion::determinant(&x, &y, &z).sign()
}

/// A positive result means the query is inside the circumsphere of a
/// positively oriented tetrahedron. An exact zero denotes a cospherical tie.
pub(super) fn sphere(points: [Point; 4], query: Point) -> Ordering {
    let delta = points.map(|p| from_fn(|i| p[i] - query[i]));
    let squared = delta.map(|[x, y, z]| x * x + y * y + z * z);
    let [a, b, c, d] = delta;
    let approx = squared[3] * det(a, b, c) - squared[2] * det(d, a, b) + squared[1] * det(c, d, a)
        - squared[0] * det(b, c, d);
    let sizes = delta.map(size);
    let bound = sizes.into_iter().product::<f64>() * sizes.into_iter().fold(0., f64::max);
    if approx.abs() > 4096. * f64::EPSILON * bound {
        return approx.total_cmp(&0.);
    }
    exact_sphere(points, query)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASIS: [Point; 4] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0.; 3]];
    #[test]
    fn a_single_binary_digit_changes_the_insphere_decision() {
        assert_eq!(orientation(BASIS), Ordering::Greater);
        assert_eq!(sphere(BASIS, [1.; 3]), Ordering::Equal);
        assert_eq!(
            sphere(BASIS, [1., 1., 1_f64.next_down()]),
            Ordering::Greater
        );
        assert_eq!(sphere(BASIS, [1., 1., 1_f64.next_up()]), Ordering::Less);
        let mut swapped = BASIS;
        swapped.swap(1, 3);
        assert_eq!(sphere(swapped, [0.25; 3]), Ordering::Less);
        assert_eq!(orientation(swapped), Ordering::Less);
    }

    #[test]
    fn a_lost_difference_survives_the_exact_path() {
        let mut plane = [[1., 0., 0.], [0., 1., 0.], [1., 1., 0.], [0., 0., 0.]];
        assert_eq!(orientation(plane), Ordering::Equal);
        plane[3][2] = 1e-25;
        assert_eq!(orientation(plane), Ordering::Greater);
        // At the origin the query is a corner. Translating a tiny distance
        // along the body diagonal goes inside, even if 1 - delta rounds to 1.
        assert_eq!(sphere(BASIS, [1e-25; 3]), Ordering::Greater);
        assert_eq!(sphere(BASIS, [-1e-25; 3]), Ordering::Less);
        let mut flat = [[1., 1., 1.], [1., 2., 1.], [2., 2., 1.], [2., 1., 1.]];
        assert_eq!(orientation(flat), Ordering::Equal);
        flat[1][2] = 1_f64.next_up();
        assert_ne!(orientation(flat), Ordering::Equal);
    }
}
