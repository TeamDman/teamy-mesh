use crate::asset::cross;
use crate::asset::dot;
use crate::asset::normalize;
use crate::asset::sub;
use std::array::from_fn;

/// Upper triangle of the sum of the outer products of neighboring plane equations.
/// Accumulate in f64 so nearly planar triangles do not suffer cancellation.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Quadric([f64; 10]);
impl Quadric {
    pub(super) fn plane([first, second, third]: [[f32; 3]; 3]) -> Self {
        let normal = normalize(cross(sub(second, first), sub(third, first)));
        let [x, y, z] = normal.map(f64::from);
        let w = -(x * f64::from(first[0]) + y * f64::from(first[1]) + z * f64::from(first[2]));
        Self([
            x * x,
            x * y,
            x * z,
            x * w,
            y * y,
            y * z,
            y * w,
            z * z,
            z * w,
            w * w,
        ])
    }
    pub(super) fn plus(self, other: Self) -> Self {
        Self(from_fn(|i| self.0[i] + other.0[i]))
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "World coordinates and costs are bounded by the input validation"
    )]
    pub(super) fn candidate(self, left: [f32; 3], right: [f32; 3]) -> ([f32; 3], f32) {
        let [xx, xy, xz, xw, yy, yz, yw, zz, zw, ww] = self.0;
        let [mx, my, mz] = from_fn(|i| f64::midpoint(f64::from(left[i]), f64::from(right[i])));
        let edge = sub(right, left);
        let length2 = f64::from(dot(edge, edge));
        // Penalize displacement from the midpoint to make the problem positive definite
        // on broad flat faces. Solve for a displacement, then keep it inside the edge ball.
        let ridge = 1e-6 * (xx + yy + zz).max(1.);
        let dx = -(xx * mx + xy * my + xz * mz + xw);
        let dy = -(xy * mx + yy * my + yz * mz + yw);
        let dz = -(xz * mx + yz * my + zz * mz + zw);
        let ax = xx + ridge;
        let ay = yy + ridge;
        let az = zz + ridge;
        let cxx = ay * az - yz * yz;
        let cxy = xz * yz - xy * az;
        let cxz = xy * yz - xz * ay;
        let cyy = ax * az - xz * xz;
        let cyz = xz * xy - ax * yz;
        let czz = ax * ay - xy * xy;
        let inv = (ax * cxx + xy * cxy + xz * cxz).recip();
        let vx = (cxx * dx + cxy * dy + cxz * dz) * inv;
        let vy = (cxy * dx + cyy * dy + cyz * dz) * inv;
        let vz = (cxz * dx + cyz * dy + czz * dz) * inv;
        let distance2 = vx * vx + vy * vy + vz * vz;
        let factor = if distance2 > 0.25 * length2 {
            0.5 * (length2 / distance2).sqrt()
        } else {
            1.
        };
        let [x, y, z] = [mx + vx * factor, my + vy * factor, mz + vz * factor];
        let cost = xx * x * x
            + yy * y * y
            + zz * z * z
            + 2. * (xy * x * y + xz * x * z + yz * y * z + xw * x + yw * y + zw * z)
            + ww;
        (
            [x as f32, y as f32, z as f32],
            (cost.max(0.) + length2 * 1e-5) as f32,
        )
    }
}
