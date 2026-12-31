use crate::asset::dot;

pub(super) type Vec3 = [f32; 3];

/// Blender's orthographic track axes in world space. The camera looks
/// down local -Z. Top and bottom views include the pole rotation.
pub(super) struct Camera {
    pub(super) right: Vec3,
    pub(super) up: Vec3,
    pub(super) axis: Vec3,
}
impl Camera {
    pub(super) fn six() -> [Self; 6] {
        const X: Vec3 = [1., 0., 0.];
        const Y: Vec3 = [0., 1., 0.];
        const Z: Vec3 = [0., 0., 1.];
        const NX: Vec3 = [-1., 0., 0.];
        const NY: Vec3 = [0., -1., 0.];
        const NZ: Vec3 = [0., 0., -1.];
        [
            [Y, Z, X],
            [NX, Z, Y],
            [NY, Z, NX],
            [X, Z, NY],
            [NX, NY, Z],
            [NX, Y, NZ],
        ]
        .map(|[right, up, axis]| Self { right, up, axis })
    }
    pub(super) fn matrix(&self) -> [f32; 12] {
        let [rx, ry, rz] = self.right;
        let [ux, uy, uz] = self.up;
        let [ax, ay, az] = self.axis;
        [rx, ry, rz, 0., ux, uy, uz, 0., ax, ay, az, -1.5]
    }
    pub(super) fn project(&self, p: Vec3) -> Vec3 {
        [
            dot(self.right, p).mul_add(512., 255.5),
            dot(self.up, p).mul_add(-512., 255.5),
            dot(self.axis, p),
        ]
    }
}
