use super::VIEW;
use super::bundle::floats;
use super::confidence;
use super::projection::Projection;
use eyre::Result;
use eyre::ensure;
use std::path::Path;
use teamy_cancellation::CancellationScope;

const PIXELS: usize = 6 * VIEW * VIEW;
pub(super) struct Passes {
    depth: Vec<[f32; 1]>,
    position: Vec<[f32; 3]>,
    cosine: Vec<[f32; 1]>,
    cameras: Vec<[f32; 12]>,
    albedo: Vec<[f32; 1]>,
    material: Vec<[f32; 1]>,
}
impl Passes {
    pub(super) fn read(views: &Path, maps: &Path, cancel: &CancellationScope) -> Result<Self> {
        let load = |name| -> Result<Vec<[f32; 1]>> {
            let v = floats(maps, name, &[1, 3, 1536, 1024], 3 * PIXELS, 1., cancel)?;
            ensure!(
                v.as_flattened().iter().all(|x| *x >= 0.),
                "Negative {name} value"
            );
            Ok(v)
        };
        Ok(Self {
            depth: floats(views, "depth", &[6, 512, 512], PIXELS, 1.000_001, cancel)?,
            position: floats(views, "position", &[6, 512, 512, 3], PIXELS, 1., cancel)?,
            cosine: floats(views, "cosine", &[6, 512, 512], PIXELS, 1.000_001, cancel)?,
            cameras: floats(views, "world_to_camera", &[6, 3, 4], 6, 4., cancel)?,
            albedo: load("albedo")?,
            material: load("material")?,
        })
    }
    pub(super) fn projection(
        &self,
        index: usize,
        cancel: &CancellationScope,
    ) -> Result<Projection<'_>> {
        let range = index * VIEW * VIEW..(index + 1) * VIEW * VIEW;
        let confidence = confidence::compute(
            index,
            &self.depth.as_flattened()[range.clone()],
            &self.cosine.as_flattened()[range.clone()],
            cancel,
        )?;
        let base = (index / 2) * VIEW * 2 * VIEW + (index % 2) * VIEW;
        let mut channels = Vec::with_capacity(VIEW * VIEW);
        let a = self.albedo.as_flattened();
        let m = self.material.as_flattened();
        for row in 0..VIEW {
            if row.is_multiple_of(16) {
                cancel.bail_if_cancelled()?;
            }
            for x in 0..VIEW {
                let j = base + row * VIEW * 2 + x;
                channels.push([a[j], a[j + PIXELS], a[j + 2 * PIXELS], m[j + PIXELS], m[j]]);
            }
        }
        Projection::new(
            &self.position[range],
            self.cameras[index],
            confidence,
            channels,
            cancel,
        )
    }
}
