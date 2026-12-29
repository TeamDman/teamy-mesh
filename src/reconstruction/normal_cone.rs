use crate::asset::add;
use crate::asset::dot;
use crate::asset::scale;
use crate::asset::sub;

#[derive(Clone, Copy, Default)]
pub(super) struct NormalCone {
    pub axis: [f32; 3],
    pub radius: f32,
}

fn unit(n: [f32; 3], floor: f32) -> [f32; 3] {
    let size = dot(n, n).sqrt().max(floor);
    n.map(|v| v / size)
}

impl NormalCone {
    pub(super) fn from_normal(n: [f32; 3]) -> Self {
        Self {
            axis: unit(n, 1e-20),
            radius: 0.,
        }
    }

    pub(super) fn cover(&mut self, normal: [f32; 3]) {
        let distance = dot(self.axis, normal).clamp(-1., 1.).acos();
        self.radius = self.radius.max(distance);
    }

    /// Project the two spherical caps on their great circle and take the
    /// midpoint of the smallest enclosing interval.
    pub(super) fn combine(self, other: Self) -> Self {
        let cosine = dot(self.axis, other.axis).clamp(-1., 1.);
        let angle = cosine.acos();
        let start = (-self.radius).min(angle - other.radius);
        let end = self.radius.max(angle + other.radius);
        let offset = f32::midpoint(end, start);
        let across = unit(sub(other.axis, scale(self.axis, cosine)), 1e-12);
        let axis = add(scale(self.axis, offset.cos()), scale(across, offset.sin()));
        Self {
            axis: unit(axis, 1e-12),
            radius: (end - start) * 0.5,
        }
    }

    /// Quantization is part of PEC's deterministic edge tie break. Keep
    /// the original angle for the cutoff check.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Cone radii are finite, nonnegative angles no larger than two pi"
    )]
    pub(super) fn rank(self) -> u32 {
        (self.radius * 1_000_000.) as u32
    }
}
