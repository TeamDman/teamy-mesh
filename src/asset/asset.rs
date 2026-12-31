use super::Inspection;
use super::OverlapReport;
use super::glb::Glb;
use super::overlap_index::scan;
use crate::file_io as io;
use crate::sdk::Progress;
use eyre::Result;
use image::RgbImage;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// A static indexed mesh. Bare geometry uses a display-only clay material.
#[derive(Debug)]
pub struct Asset {
    pub(crate) has_material: bool,
    pub(crate) positions: Vec<[f32; 3]>,
    pub(crate) normals: Vec<[f32; 3]>,
    pub(crate) uv: Vec<[f32; 2]>,
    pub(crate) faces: Vec<[usize; 3]>,
    pub(crate) base: RgbImage,
    pub(crate) surface: RgbImage,
    pub(crate) factors: [f64; 2],
    pub(crate) double_sided: bool,
    pub(crate) generator: Option<String>,
    pub(crate) bytes: usize,
}

impl Asset {
    /// # Errors
    /// Returns the source, validation or cancellation error.
    pub fn open(path: &Path, cancel: &CancellationScope) -> Result<Self> {
        Self::decode(&io::read(path, cancel)?, cancel)
    }
    /// # Errors
    /// Rejects external content, unsupported layouts or inconsistent embedded data.
    pub fn decode(bytes: &[u8], cancel: &CancellationScope) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        Glb::parse(bytes)?.asset(cancel)
    }
    /// # Errors
    /// Rejects invalid geometry and propagates cancellation.
    pub fn inspect(&self, cancel: &CancellationScope) -> Result<Inspection> {
        super::topology::inspect(self, cancel)
    }
    /// Run the standard audit, followed by bounded open-interior checks on
    /// the original faces in world and UV coordinates. Either search can
    /// return a partial result with the `overlap_limit_reached` review flag.
    /// # Errors
    /// Rejects invalid geometry and propagates cancellation.
    pub fn inspect_overlaps(
        &self,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Inspection> {
        let mut report = self.inspect(cancel)?;
        let geometry = scan(&self.positions, &self.faces, &mut observe, cancel)?;
        let uv = if self.has_material {
            scan(&self.uv, &self.faces, &mut observe, cancel)?
        } else {
            super::OverlapCounts {
                complete: true,
                ..Default::default()
            }
        };
        if geometry.overlapping_pairs > 0 {
            report.review.push("geometry_overlap".into());
        }
        if uv.overlapping_pairs > 0 {
            report.review.push("uv_overlap".into());
        }
        if !geometry.complete || !uv.complete {
            report.review.push("overlap_limit_reached".into());
        }
        report.overlaps = Some(OverlapReport { geometry, uv });
        Ok(report)
    }
    /// Triangle positions in the original index order. The zero-based
    /// iterator index is the face ID reported by the intersection audit.
    pub fn triangles(&self) -> impl ExactSizeIterator<Item = [[f32; 3]; 3]> + '_ {
        self.faces
            .iter()
            .map(|face| face.map(|i| self.positions[i]))
    }
    /// Renderer inputs. For geometry-only files these are one-pixel
    /// display swatches. Use `has_material` to identify embedded PNGs.
    #[must_use]
    pub fn maps(&self) -> [&RgbImage; 2] {
        [&self.base, &self.surface]
    }
}
