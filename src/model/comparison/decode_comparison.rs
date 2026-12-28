use super::cells::Cells;
use super::faces;
use super::packet::Packet;
use super::sample_error::SampleError;
use crate::file_io;
use crate::model::DecodeReport;
use crate::model::DecodeTarget;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Diagnostic comparison of two sparse decodes from identical weights and latents.
/// Exact ordinal connectivity and subdivision masks remain mandatory for a pass.
#[derive(Clone, Debug, Facet, PartialEq)]
pub struct DecodeComparison {
    pub torch_version: String,
    pub reference_cells: usize,
    pub native_cells: usize,
    pub shared_cells: usize,
    /// Child decisions differing at parents shared by both decoders.
    pub bit_differences: [usize; 4],
    /// Zero-based level, reference parent ordinal and child index.
    pub first_difference: Option<[u32; 3]>,
    pub reference_triangles: usize,
    pub native_triangles: usize,
    /// Identical pairs of triangles after cell mapping. Winding and diagonal matter.
    pub matching_pairs: usize,
    pub identical_indices: bool,
    pub positions: SampleError,
    pub materials: SampleError,
    pub passed: bool,
}

impl DecodeComparison {
    /// Read saved native decoder receipts and an isolated reference packet.
    /// No model or device is loaded. A valid measurement may have `passed=false`.
    ///
    /// # Errors
    /// Rejects malformed packets, mismatched inputs, nonfinite values and cancellation.
    pub fn read(
        surface: &Path,
        appearance: &Path,
        reference: &Path,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let shape = DecodeReport::receipt(surface, DecodeTarget::Surface, cancel)?;
        let paint = DecodeReport::receipt(appearance, DecodeTarget::Texture, cancel)?;
        ensure!(
            shape.output_cells == paint.output_cells
                && shape.occupancy_sha256 == paint.occupancy_sha256
                && shape.guide_sha256 == paint.guide_sha256
                && shape.files.get("subdivisions.bin") == shape.guide_sha256.as_ref(),
            "Mismatched decoder guides"
        );
        let bytes = file_io::read_limited(reference, 256 * 1024 * 1024, cancel)?;
        let packet = Packet::read(&bytes, &shape, &paint, cancel)?;
        let guide =
            file_io::read_limited(&surface.join("subdivisions.bin"), 4 * 1024 * 1024, cancel)?;
        ensure!(
            shape.guide_sha256.as_ref() == Some(&file_io::digest(&guide, cancel)?),
            "Guide digest mismatch"
        );
        let levels =
            DecodeReport::subdivisions(&guide, &shape.occupancy_sha256, packet.levels[0].len())?;
        let cells = Cells::read(packet.levels, &levels, cancel)?;
        let native_cells = shape.output_cells;
        let reference_cells = cells.reference.len();
        ensure!(
            cells.native.len() == native_cells,
            "Inconsistent final cell count"
        );
        let native_triangles = shape.triangles.ok_or_else(|| eyre!("No surface faces"))?;
        ensure!(
            (1..=DecodeReport::MAX_RAW_TRIANGLES).contains(&native_triangles),
            "Invalid face count"
        );
        let positions = SampleError::compare::<3>(
            &cells,
            packet.positions,
            &shape.checked_file(surface, "vertices.f32", 12 * native_cells, cancel)?,
            0.00002,
            cancel,
        )?;
        let materials = SampleError::compare::<6>(
            &cells,
            packet.materials,
            &paint.checked_file(appearance, "materials.f32", 24 * native_cells, cancel)?,
            0.003,
            cancel,
        )?;
        let indices =
            shape.checked_file(surface, "triangles.u32", 12 * native_triangles, cancel)?;
        let reference_triangles = packet.faces.len() / 12;
        let matching_pairs = faces::matching(&cells, packet.faces, &indices, cancel)?;
        let identical_indices = packet.faces == indices;
        let passed = cells.first.is_none()
            && identical_indices
            && positions.above_limit == 0
            && materials.above_limit == 0;
        Ok(Self {
            torch_version: packet.version,
            reference_cells,
            native_cells,
            shared_cells: cells.shared,
            bit_differences: cells.differences,
            first_difference: cells.first,
            reference_triangles,
            native_triangles,
            matching_pairs,
            identical_indices,
            positions,
            materials,
            passed,
        })
    }
}
