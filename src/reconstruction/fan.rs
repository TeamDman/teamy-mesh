use super::surface::Surface;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::sub;

pub(super) fn next(corner: u32) -> u32 {
    if corner % 3 == 2 {
        corner - 2
    } else {
        corner + 1
    }
}

/// A closed dual grid has either one or two oppositely oriented pairs
/// along an edge. With two pairs, prefer faces whose normals agree.
pub(super) struct Fan {
    pub(super) edge: [u32; 2],
    pub(super) pairs: [[u32; 2]; 2],
    pub(super) margin: f32,
}

impl Fan {
    pub(super) fn new(source: &Surface, edge: [u32; 2], halves: [u32; 4]) -> Self {
        let [a, b, c, d] = halves.map(|id| {
            let [p, q, r] = source.faces[id as usize / 3].map(|v| source.points[v as usize]);
            let n = cross(sub(q, p), sub(r, p));
            let length = dot(n, n).sqrt().max(1e-12);
            n.map(|x| x / length)
        });
        let first = dot(a, c);
        let last = dot(b, d);
        let alternate = dot(a, d) + dot(b, c);
        let mut result = Self {
            edge,
            pairs: [[halves[0], halves[2]], [halves[1], halves[3]]],
            margin: (alternate - first - last).abs(),
        };
        if alternate > first + last {
            result.flip();
        }
        result
    }

    pub(super) fn flip(&mut self) {
        let [[a, c], [b, d]] = self.pairs;
        self.pairs = [[a, d], [b, c]];
    }
}
