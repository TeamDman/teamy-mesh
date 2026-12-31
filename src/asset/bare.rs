//! Position-only output from the geometry stage. Its original bytes
//! remain exportable. Display normals and clay color are never exported.
use super::Asset;
use super::add;
use super::cross;
use super::normalize;
use super::sub;
use eyre::Result;
use eyre::ensure;
use image::Rgb;
use image::RgbImage;
use teamy_cancellation::CancellationScope;

impl Asset {
    pub(super) fn bare(
        positions: Vec<[f32; 3]>,
        faces: Vec<[usize; 3]>,
        generator: Option<String>,
        bytes: usize,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        // Indices have already passed Glb::faces. Bound the finite domain
        // before accumulating area-weighted normals for the renderer.
        let mut normals = vec![[0.; 3]; positions.len()];
        for (i, p) in positions.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                p.iter().all(|value| value.abs() <= 1e4),
                "Position exceeds supported extent"
            );
        }
        for (i, face) in faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = face.map(|index| positions[index]);
            let direction = cross(sub(b, a), sub(c, a));
            for &vertex in face {
                normals[vertex] = add(normals[vertex], direction);
            }
        }
        for (i, n) in normals.iter_mut().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            *n = normalize(*n);
        }
        Ok(Self {
            uv: vec![[0., 0.]; positions.len()],
            positions,
            normals,
            faces,
            base: RgbImage::from_pixel(1, 1, Rgb([180, 194, 208])),
            surface: RgbImage::from_pixel(1, 1, Rgb([0, 172, 0])),
            factors: [1., 0.],
            double_sided: false,
            generator,
            bytes,
            has_material: false,
        })
    }
    /// Whether the source file contains a PBR atlas.
    #[must_use]
    pub fn has_material(&self) -> bool {
        self.has_material
    }
}
