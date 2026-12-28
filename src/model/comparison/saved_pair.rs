use crate::file_io;
use crate::model::DecodeReport;
use crate::model::DecodeTarget;
use crate::model::Precision;
use crate::model::Role;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Provenance and payload identities for one saved native surface and its
/// own material decoder. Load the large payloads separately as needed.
pub(super) struct SavedPair<'a> {
    pub shape: DecodeReport,
    pub paint: DecodeReport,
    pub levels: [Vec<u8>; 4],
    pub triangles: usize,
    surface: &'a Path,
    appearance: &'a Path,
}

impl<'a> SavedPair<'a> {
    pub fn open(
        surface: &'a Path,
        appearance: &'a Path,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let shape = DecodeReport::receipt(surface, DecodeTarget::Surface, cancel)?;
        let paint = DecodeReport::receipt(appearance, DecodeTarget::Texture, cancel)?;
        for (report, role) in [(&shape, Role::Shape), (&paint, Role::Texture)] {
            let expected = &report.weights.expected_sha256;
            ensure!(
                report.precision == Precision::F32
                    && report.weights.role == role
                    && report.weights.verified_sha256.as_ref() == Some(expected)
                    && [expected, &report.latent_sha256]
                        .into_iter()
                        .all(|s| s.len() == 64 && s.bytes().all(|byte| byte.is_ascii_hexdigit())),
                "Missing f32 decoder provenance for {}",
                role.name()
            );
        }
        ensure!(
            shape.output_cells == paint.output_cells
                && shape.occupancy_sha256 == paint.occupancy_sha256
                && shape.guide_sha256 == paint.guide_sha256
                && shape.grid_counts == paint.grid_counts
                && shape.files.get("subdivisions.bin") == shape.guide_sha256.as_ref(),
            "Mismatched decoder guides"
        );
        let triangles = shape.triangles.ok_or_else(|| eyre!("No surface faces"))?;
        ensure!(
            (1..=DecodeReport::MAX_RAW_TRIANGLES).contains(&triangles),
            "Invalid face count"
        );
        let guide =
            file_io::read_limited(&surface.join("subdivisions.bin"), 4 * 1024 * 1024, cancel)?;
        ensure!(
            shape.guide_sha256.as_ref() == Some(&file_io::digest(&guide, cancel)?),
            "Guide digest mismatch"
        );
        let roots = *shape
            .grid_counts
            .first()
            .ok_or_else(|| eyre!("Missing root count"))?;
        let levels: [Vec<u8>; 4] =
            DecodeReport::subdivisions(&guide, &shape.occupancy_sha256, roots)?
                .try_into()
                .map_err(|levels: Vec<Vec<u8>>| {
                    eyre!("Expected four decoder levels, read {}", levels.len())
                })?;
        ensure!(
            shape
                .grid_counts
                .iter()
                .copied()
                .eq(levels.iter().map(Vec::len).chain([shape.output_cells])),
            "Unexpected decoder subdivision counts"
        );
        Ok(Self {
            shape,
            paint,
            levels,
            triangles,
            surface,
            appearance,
        })
    }
    pub fn positions(&self, cancel: &CancellationScope) -> Result<Vec<u8>> {
        self.shape.checked_file(
            self.surface,
            "vertices.f32",
            12 * self.shape.output_cells,
            cancel,
        )
    }
    pub fn materials(&self, cancel: &CancellationScope) -> Result<Vec<u8>> {
        self.paint.checked_file(
            self.appearance,
            "materials.f32",
            24 * self.paint.output_cells,
            cancel,
        )
    }
    pub fn indices(&self, cancel: &CancellationScope) -> Result<Vec<u8>> {
        self.shape
            .checked_file(self.surface, "triangles.u32", 12 * self.triangles, cancel)
    }
}
