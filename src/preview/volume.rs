use super::Camera;
use super::render;
use crate::asset::Asset;
use crate::sdk::JobVolume;
use eyre::Result;
use image::Rgb;
use image::RgbImage;
use image::RgbaImage;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Interactive cell preview from a TRELLIS occupancy mask.
/// Only a renderer can use the transient shaded geometry.
#[derive(Debug)]
pub struct Volume {
    receipt: JobVolume,
    pub(crate) geometry: Asset,
}

fn orient([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x, z, -y]
}

fn quad(asset: &mut Asset, origin: [f32; 3], axis: usize, positive: bool) {
    let mut normal = [0.; 3];
    normal[axis] = if positive { 1. } else { -1. };
    let first = asset.positions.len();
    let u = (axis + 1) % 3;
    let v = (axis + 2) % 3;
    for [a, b] in [[0., 0.], [1., 0.], [1., 1.], [0., 1.]] {
        let mut p = origin;
        if positive {
            p[axis] += 1.;
        }
        p[u] += a;
        p[v] += b;
        asset.positions.push(orient(p));
        asset.normals.push(orient(normal));
        asset.uv.push([0.; 2]);
    }
    let indices = if positive {
        [[0, 1, 2], [2, 3, 0]]
    } else {
        [[0, 2, 1], [2, 0, 3]]
    };
    asset
        .faces
        .extend(indices.map(|face| face.map(|i| first + i)));
}

impl Volume {
    /// Load an x-major binary mask. Positive Z in the model becomes up in the viewport.
    ///
    /// # Errors
    /// Rejects unsupported dimensions, non-binary masks, empty or oversized grids and cancellation.
    pub fn open(path: &Path, cancel: &CancellationScope) -> Result<Self> {
        let (receipt, mask) = JobVolume::read(path, cancel)?;
        let edge = usize::from(receipt.side);
        let mut geometry = Asset {
            positions: Vec::new(),
            normals: Vec::new(),
            faces: Vec::new(),
            uv: Vec::new(),
            // A single solid swatch keeps the existing viewport lighting and camera.
            base: RgbImage::from_pixel(1, 1, Rgb([92, 212, 192])),
            surface: RgbImage::from_pixel(1, 1, Rgb([0, 206, 0])),
            factors: [1., 0.],
            has_material: false,
            double_sided: false,
            generator: None,
            bytes: 0,
        };
        let step = [edge * edge, edge, 1];
        for (i, flag) in mask.iter().copied().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            if flag == 0 {
                continue;
            }
            let point = step.map(|s| i / s % edge);
            let origin = [
                f32::from(u8::try_from(point[0])?),
                f32::from(u8::try_from(point[1])?),
                f32::from(u8::try_from(point[2])?),
            ];
            for axis in 0..3 {
                // Test the coordinate before indexing. Opposite ends of a row never touch.
                if point[axis] == 0 || mask[i - step[axis]] == 0 {
                    quad(&mut geometry, origin, axis, false);
                }
                if point[axis] + 1 == edge || mask[i + step[axis]] == 0 {
                    quad(&mut geometry, origin, axis, true);
                }
            }
        }
        Ok(Self { receipt, geometry })
    }
    #[must_use]
    pub const fn receipt(&self) -> &JobVolume {
        &self.receipt
    }
    /// Render the cell exterior with the same camera as the final asset.
    ///
    /// # Errors
    /// Returns invalid view, overdraw and cancellation errors.
    pub fn render(
        &self,
        camera: Camera,
        size: [u32; 2],
        cancel: &CancellationScope,
    ) -> Result<RgbaImage> {
        render(&self.geometry, camera, size, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::cross;
    use crate::asset::dot;
    use crate::asset::sub;
    use std::fs;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn only_adjacent_faces_are_culled_and_all_normals_face_outward() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let tmp = tempfile::tempdir()?;
            let path = tmp.path().join("grid.u8");
            for (cells, expected) in [
                ([0, 1], 20),
                ([31, 32], 24),
                ([1023, 1024], 24),
                ([0, 32767], 24),
            ] {
                let mut grid = vec![0; 32768];
                for i in cells {
                    grid[i] = 1;
                }
                fs::write(&path, grid)?;
                let volume = Volume::open(&path, &scope)?;
                let asset = &volume.geometry;
                assert_eq!(asset.faces.len(), expected);
                assert_eq!(volume.receipt().occupied, 2);
                for &[a, b, c] in &asset.faces {
                    let [p, q, r] = [a, b, c].map(|i| asset.positions[i]);
                    assert!(dot(cross(sub(q, p), sub(r, p)), asset.normals[a]) > 0.99);
                }
                let img = volume.render(Camera::default(), [128, 128], &scope)?;
                assert!(img.pixels().any(|p| p.0[3] != 0));
            }
            Ok(())
        })
    }

    #[test]
    fn reject_invalid_or_cancelled_grid_reads() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let tmp = tempfile::tempdir()?;
            let path = tmp.path().join("grid.u8");
            for bytes in [
                vec![0; 32],
                vec![0; 32768],
                vec![1; 32768],
                vec![2; 32768],
                vec![0; 262_145],
            ] {
                fs::write(&path, bytes)?;
                let _ = Volume::open(&path, &scope).unwrap_err();
            }
            let mut grid = vec![0; 262_144];
            grid[0] = 1;
            fs::write(&path, grid)?;
            assert_eq!(Volume::open(&path, &scope)?.receipt().side, 64);
            scope.request_cancel("Test interrupted");
            let _ = Volume::open(&path, &scope).unwrap_err();
            Ok(())
        })
    }
}
