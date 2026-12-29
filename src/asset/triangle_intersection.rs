//! Triangle-interior tests for optional GLB inspection. A contact on the
//! boundary of either triangle does not count. Inputs come from finite f32
//! accessors. All subtractions and products below use f64.
use super::overlap_kind::OverlapKind;
use std::array::from_fn;

type Point = [f64; 3];
pub(super) type Triangle = [Point; 3];

pub(super) fn triangle<const N: usize>(values: &[[f32; N]], face: [usize; 3]) -> Triangle {
    face.map(|index| {
        let row = values[index];
        [
            f64::from(row[0]),
            f64::from(row[1]),
            f64::from(row.get(2).copied().unwrap_or_default()),
        ]
    })
}

fn delta(left: Point, right: Point) -> Point {
    from_fn(|k| left[k] - right[k])
}

fn cross(left: Point, right: Point) -> Point {
    from_fn(|k| {
        let first = (k + 1) % 3;
        let second = (k + 2) % 3;
        left[first] * right[second] - left[second] * right[first]
    })
}

fn normal([first, second, third]: Triangle) -> Point {
    cross(delta(second, first), delta(third, first))
}

fn magnitude(v: Point) -> f64 {
    v.into_iter().map(f64::abs).fold(0., f64::max)
}

fn axis(v: Point) -> usize {
    (1..3).fold(
        0,
        |best, k| if v[k].abs() > v[best].abs() { k } else { best },
    )
}

pub(super) fn valid(t: Triangle) -> bool {
    magnitude(normal(t)) > 0.
}

fn area(origin: Point, side: Point, p: Point, drop_axis: usize) -> f64 {
    let first = (drop_axis + 1) % 3;
    let second = (drop_axis + 2) % 3;
    let edge = delta(side, origin);
    let direction = delta(p, origin);
    let a = edge[first] * direction[second];
    let b = edge[second] * direction[first];
    let det = a - b;
    if det.abs() <= 32. * f64::EPSILON * (a.abs() + b.abs()) {
        0.
    } else {
        det
    }
}

fn edges_accept(left: Triangle, right: Triangle, drop_axis: usize) -> bool {
    // A separating edge with all opposing points outside or exactly on the
    // edge excludes positive area. Reversed winding uses the opposite sign.
    let sign = area(left[0], left[1], left[2], drop_axis);
    if sign == 0. {
        return false;
    }
    (0..3).all(|i| {
        right.into_iter().any(|p| {
            let other = area(left[i], left[(i + 1) % 3], p, drop_axis);
            if sign > 0. { other > 0. } else { other < 0. }
        })
    })
}

fn area_overlap(left: Triangle, right: Triangle, drop_axis: usize) -> bool {
    edges_accept(left, right, drop_axis) && edges_accept(right, left, drop_axis)
}

fn sided(plane: Triangle, test: Triangle) -> Point {
    let norm = normal(plane);
    let size = magnitude(delta(plane[1], plane[0])) * magnitude(delta(plane[2], plane[0]));
    test.map(|p| {
        let diff = delta(p, plane[0]);
        let signed = norm[0] * diff[0] + norm[1] * diff[1] + norm[2] * diff[2];
        // Compare in the local triangle's units, including cross-product error.
        if signed.abs() <= 96. * f64::EPSILON * size * magnitude(diff) {
            0.
        } else {
            signed
        }
    })
}

fn straddles(side: Point) -> bool {
    side.iter().any(|&v| v < 0.) && side.iter().any(|&v| v > 0.)
}

fn interval(tri: Triangle, side: Point, coord: usize, origin: f64) -> [f64; 2] {
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let offset = tri[i][coord] - origin;
        let x = if side[i] == 0. {
            offset
        } else if side[j] != 0. && side[i].is_sign_positive() != side[j].is_sign_positive() {
            offset + (tri[j][coord] - tri[i][coord]) * (side[i] / (side[i] - side[j]))
        } else {
            continue;
        };
        low = low.min(x);
        high = high.max(x);
    }
    [low, high]
}

pub(super) fn classify(left: Triangle, right: Triangle, uv: bool) -> Option<OverlapKind> {
    if uv {
        return area_overlap(left, right, 2).then_some(OverlapKind::Uv);
    }
    let a = sided(right, left);
    if !straddles(a) && magnitude(a) > 0. {
        return None;
    }
    let b = sided(left, right);
    if magnitude(a) == 0. && magnitude(b) == 0. {
        return area_overlap(left, right, axis(normal(left))).then_some(OverlapKind::Coplanar);
    }
    if !straddles(a) || !straddles(b) {
        return None;
    }
    let common = cross(normal(left), normal(right));
    if magnitude(common) == 0. {
        return None;
    }
    let coord = axis(common);
    let origin = left[0][coord];
    let first = interval(left, a, coord, origin);
    let second = interval(right, b, coord, origin);
    let shared = first[1].min(second[1]) - first[0].max(second[0]);
    let scale = left
        .into_iter()
        .chain(right)
        .map(|p| (p[coord] - origin).abs())
        .fold(0., f64::max);
    (shared > 256. * f64::EPSILON * scale).then_some(OverlapKind::Crossing)
}

// Reconstruct the two points cut by the opposing plane only for a
// selected pair. The full audit retains the scalar interval fast path.
fn section(tri: Triangle, side: Point, coord: usize) -> Option<[Point; 2]> {
    let mut points = [[0.; 3]; 2];
    let mut n = 0;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let p = if side[i] == 0. {
            tri[i]
        } else if side[j] != 0. && side[i].is_sign_positive() != side[j].is_sign_positive() {
            let t = side[i] / (side[i] - side[j]);
            from_fn(|k| tri[i][k] + (tri[j][k] - tri[i][k]) * t)
        } else {
            continue;
        };
        *points.get_mut(n)? = p;
        n += 1;
    }
    if points[0][coord] > points[1][coord] {
        points.swap(0, 1);
    }
    (n == 2).then_some(points)
}

/// Only a strict 3D crossing has a unique segment. A coplanar overlap is an area.
pub(super) fn segment(left: Triangle, right: Triangle) -> Option<[Point; 2]> {
    if classify(left, right, false) != Some(OverlapKind::Crossing) {
        return None;
    }
    let coord = axis(cross(normal(left), normal(right)));
    let [a, b] = section(left, sided(right, left), coord)?;
    let [c, d] = section(right, sided(left, right), coord)?;
    Some([
        if a[coord] > c[coord] { a } else { c },
        if b[coord] < d[coord] { b } else { d },
    ])
}

pub(crate) fn contact(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> bool {
    let widen = |p: [f32; 3]| p.map(f64::from);
    classify(a.map(widen), b.map(widen), false).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLAT: Triangle = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    fn both(a: Triangle, b: Triangle, expected: Option<OverlapKind>) {
        for p in [
            [0, 1, 2],
            [1, 2, 0],
            [2, 1, 0],
            [1, 0, 2],
            [2, 0, 1],
            [0, 2, 1],
        ] {
            for q in [[0, 1, 2], [1, 2, 0], [2, 1, 0]] {
                let x = p.map(|i| a[i]);
                let y = q.map(|i| b[i]);
                assert_eq!(classify(x, y, false), expected);
                assert_eq!(classify(y, x, false), expected);
            }
        }
    }

    #[test]
    fn surface_witness_clips_both_ends_and_ignores_coplanar_contacts() {
        let crossing = [[0.25, -0.5, -1.], [0.25, -0.5, 1.], [0.25, 1.5, 0.]];
        let clipped = [[0.25, 0., 0.], [0.25, 0.75, 0.]];
        for order in [[0, 1, 2], [2, 0, 1], [1, 0, 2]] {
            let other = order.map(|i| crossing[i]);
            assert_eq!(segment(FLAT, other), Some(clipped));
            assert_eq!(segment(other, FLAT), Some(clipped));
        }
        assert_eq!(segment(FLAT, FLAT), None);
        let touch = [[0., 0., 0.], [1., 0., 0.], [0., -1., 0.]];
        assert_eq!(segment(FLAT, touch), None);
    }

    #[test]
    fn open_interiors_ignore_edges_vertices_and_tangency() {
        both(FLAT, [[0., 0., 0.], [1., 0., 0.], [0., -1., 0.]], None);
        both(FLAT, [[0., 0., 0.], [1., 0., 0.], [0.2, 0.2, 1.]], None);
        both(FLAT, [[1., 0., 0.], [2., 0., 0.], [1., 1., 0.]], None);
        both(
            FLAT,
            [[0.25, 0.25, 0.], [0.25, 0., 1.], [0.25, 1., 1.]],
            None,
        );
        both(FLAT, [[0.5, 0.9, 0.], [0.9, 0.5, 0.], [0.9, 0.9, 0.]], None);
        both(
            FLAT,
            [[0.5, 0.9, 1.], [0.5, 0.9, -1.], [0.5, 1.2, 0.]],
            None,
        );
        both(
            FLAT,
            [[0.5, 0.5, 1.], [0.5, 0.5, -1.], [0.5, 1.5, 0.]],
            None,
        );
    }
    #[test]
    fn detect_duplicate_containment_and_strict_crossing_at_different_scales() {
        let inner = [[0.1, 0.1, 0.], [0.2, 0.1, 0.], [0.1, 0.2, 0.]];
        let crossing = [[0.25, 0.25, -1.], [0.25, 0.25, 1.], [0.25, 0.75, 0.]];
        both(FLAT, FLAT, Some(OverlapKind::Coplanar));
        assert_eq!(classify(FLAT, inner, true), Some(OverlapKind::Uv));
        both(FLAT, inner, Some(OverlapKind::Coplanar));
        for scale in [1e-18, 1., 1e18] {
            let transform =
                |t: Triangle| t.map(|p| [p[2] * scale + 2. * scale, p[0] * scale, p[1] * scale]);
            both(
                transform(FLAT),
                transform(inner),
                Some(OverlapKind::Coplanar),
            );
            both(
                transform(FLAT),
                transform(crossing),
                Some(OverlapKind::Crossing),
            );
        }
        assert!(!valid([FLAT[0]; 3]));
    }
}
