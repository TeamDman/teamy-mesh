//! Closest point on a triangle by Voronoi region, in the device's
//! float32 evaluation order. Products round before the three-term sum.
use crate::asset::add;
use crate::asset::scale;
use crate::asset::sub;

fn product(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
    lhs[0] * rhs[0] + lhs[2] * rhs[2] + lhs[1] * rhs[1]
}

pub(super) fn squared(a: [f32; 3], b: [f32; 3]) -> f32 {
    let diff = sub(a, b);
    product(diff, diff)
}

pub(super) fn point(query: [f32; 3], [a, b, c]: [[f32; 3]; 3]) -> [f32; 3] {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let offset = sub(query, a);
    let (d1, d2) = (product(ab, offset), product(ac, offset));
    if d1 <= 0. && d2 <= 0. {
        return a;
    }
    let offset = sub(query, b);
    let (d3, d4) = (product(ab, offset), product(ac, offset));
    if d3 >= 0. && d4 <= d3 {
        return b;
    }
    let offset = sub(query, c);
    let (d5, d6) = (product(ab, offset), product(ac, offset));
    if d6 >= 0. && d5 <= d6 {
        return c;
    }
    let opposite_c = d1 * d4 - d3 * d2;
    if opposite_c <= 0. && d1 >= 0. && d3 <= 0. {
        return add(a, scale(ab, d1 / (d1 - d3 + 1e-20)));
    }
    let opposite_b = d5 * d2 - d1 * d6;
    if opposite_b <= 0. && d2 >= 0. && d6 <= 0. {
        return add(a, scale(ac, d2 / (d2 - d6 + 1e-20)));
    }
    let opposite_a = d3 * d6 - d5 * d4;
    let toward_c = d4 - d3;
    let toward_b = d5 - d6;
    if opposite_a <= 0. && toward_c >= 0. && toward_b >= 0. {
        return add(
            b,
            scale(sub(c, b), toward_c / (toward_c + toward_b + 1e-20)),
        );
    }
    let sum = opposite_a + opposite_b + opposite_c + 1e-20;
    add(
        add(a, scale(ab, opposite_b / sum)),
        scale(ac, opposite_c / sum),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vertices_edges_interior_and_collapsed_side() {
        let tri = [[0.; 3], [1., 0., 0.], [0., 1., 0.]];
        for (query, expected) in [
            ([-0.1, -0.1, 1.], tri[0]),
            ([2., 0., 1.], tri[1]),
            ([0., 2., 1.], tri[2]),
            ([0.25, -1., 1.], [0.25, 0., 0.]),
            ([-1., 0.25, 1.], [0., 0.25, 0.]),
            ([1., 1., 1.], [0.5, 0.5, 0.]),
            ([0.25, 0.25, 1.], [0.25, 0.25, 0.]),
        ] {
            assert!(squared(point(query, tri), expected) <= 1e-12);
        }
        assert!(squared(point([1.; 3], [[0.; 3]; 3]), [0.; 3]) <= 1e-12);
    }
}
