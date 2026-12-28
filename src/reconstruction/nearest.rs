use crate::asset::add;
use crate::asset::dot;
use crate::asset::scale;
use crate::asset::sub;

pub(super) struct Nearest {
    pub(super) distance2: f32,
    pub(super) ids: [u32; 3],
    pub(super) bary: [f32; 3],
    pub(super) visits: usize,
}
impl Default for Nearest {
    fn default() -> Self {
        Self {
            distance2: f32::INFINITY,
            ids: [0; 3],
            bary: [0.; 3],
            visits: 0,
        }
    }
}
impl Nearest {
    fn consider(&mut self, delta: [f32; 3], ids: [u32; 3], bary: [f32; 3]) {
        let distance = dot(delta, delta);
        if distance < self.distance2 {
            self.distance2 = distance;
            self.ids = ids;
            self.bary = bary;
        }
    }

    pub(super) fn project(&mut self, point: [f32; 3], ids: [u32; 3], triangle: [[f32; 3]; 3]) {
        let [a, b, c] = triangle;
        let ab = sub(b, a);
        let ac = sub(c, a);
        let ap = sub(point, a);
        let aa = dot(ab, ab);
        let bb = dot(ac, ac);
        let cross_term = dot(ab, ac);
        let det = aa * bb - cross_term * cross_term;
        if det > 1e-7 * aa * bb {
            let dab = dot(ap, ab);
            let dac = dot(ap, ac);
            let along_b = (bb * dab - cross_term * dac) / det;
            let along_c = (aa * dac - cross_term * dab) / det;
            let along_a = 1. - along_b - along_c;
            if along_a >= 0. && along_b >= 0. && along_c >= 0. {
                let delta = sub(ap, add(scale(ab, along_b), scale(ac, along_c)));
                self.consider(delta, ids, [along_a, along_b, along_c]);
                return;
            }
        }
        // The closest point is on a segment, including when the source triangle is degenerate.
        for first in 0..3 {
            let second = (first + 1) % 3;
            let edge = sub(triangle[second], triangle[first]);
            let offset = sub(point, triangle[first]);
            let t = (dot(offset, edge) / dot(edge, edge).max(1e-30)).clamp(0., 1.);
            let mut weights = [0.; 3];
            weights[first] = 1. - t;
            weights[second] = t;
            self.consider(sub(offset, scale(edge, t)), ids, weights);
        }
    }
}
