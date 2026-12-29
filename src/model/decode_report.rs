use crate::file_io;
use crate::model::DecodeTarget;
use crate::model::DecoderBatch;
use crate::model::DecoderLayer;
use crate::model::Precision;
use crate::model::WeightReport;
use crate::sdk::GpuStageMemory;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use sha2::Digest;
use sha2::Sha256;
use std::collections::BTreeMap;
use std::path::Path;
use std::path::PathBuf;
use teamy_cancellation::CancellationScope;

#[derive(Debug, Clone, PartialEq, Facet)]
pub struct DecodeReport {
    pub target: DecodeTarget,
    pub precision: Precision,
    pub weights: WeightReport,
    pub occupancy_sha256: String,
    pub latent_sha256: String,
    pub guide_sha256: Option<String>,
    pub grid_counts: Vec<usize>,
    pub output_cells: usize,
    pub triangles: Option<usize>,
    pub output: PathBuf,
    pub files: BTreeMap<String, String>,
    pub progress: Progress,
    /// Present only for an explicitly requested native CUDA decoder.
    #[facet(default)]
    pub gpu_stage: Option<GpuStageMemory>,
    /// Maximum source rows per device projection when the grid stays on the CPU.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub host_page_rows: Option<i64>,
    /// Largest single read-only copy of source features staged for a
    /// convolution. Absent for ordinary paged or fully resident passes.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub cached_source_bytes: Option<usize>,
    /// Matrix batching selected by the BF16 sparse worker or an explicit
    /// synthetic comparison.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub batch: Option<DecoderBatch>,
    /// Ordered digests from the explicit synthetic --layer-reference control.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub layers: Option<Vec<DecoderLayer>>,
}

impl DecodeReport {
    // The tiled final pass stores a compact geometry/material record per
    // child instead of allocating a second feature grid and neighbor table.
    pub(crate) const MAX_OUTPUT_CELLS: usize = 4_194_304;
    pub(crate) const MAX_RAW_TRIANGLES: usize = 8_000_000;
}

pub(super) const GUIDE_MAGIC: &[u8; 8] = b"MSHDIV01";
fn valid_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

impl DecodeReport {
    pub(crate) fn receipt(
        dir: &Path,
        target: DecodeTarget,
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
        let bytes = file_io::read_limited(&dir.join("decode.json"), 1024 * 1024, cancel)?;
        let report: DecodeReport = facet_json::from_slice(&bytes)?;
        ensure!(
            report.target == target,
            "Expected a {target:?} decoder receipt"
        );
        ensure!(
            (1..=DecodeReport::MAX_OUTPUT_CELLS).contains(&report.output_cells),
            "Invalid decoder cell count"
        );
        ensure!(
            valid_digest(&report.occupancy_sha256)
                && report.guide_sha256.as_deref().is_some_and(valid_digest),
            "Missing sparse grid or guide digest"
        );
        Ok(report)
    }

    pub(crate) fn checked_file(
        &self,
        dir: &Path,
        name: &str,
        size: usize,
        cancel: &CancellationScope,
    ) -> Result<Vec<u8>> {
        let bytes = file_io::read_limited(&dir.join(name), size, cancel)?;
        ensure!(
            bytes.len() == size && self.files.get(name) == Some(&file_io::digest(&bytes, cancel)?),
            "{name} does not match its decoder receipt"
        );
        Ok(bytes)
    }

    pub(crate) fn subdivisions(
        bytes: &[u8],
        occupancy: &str,
        count: usize,
    ) -> Result<Vec<Vec<u8>>> {
        ensure!(
            bytes.len() >= 8 + 64 + 16 + 32
                && bytes.starts_with(GUIDE_MAGIC)
                && &bytes[8..72] == occupancy.as_bytes(),
            "Guide belongs to a different occupancy grid"
        );
        let (data, checksum) = bytes.split_at(bytes.len() - 32);
        ensure!(
            &*Sha256::digest(data) == checksum,
            "Damaged subdivision guide"
        );
        let mut rest = &data[72..];
        let mut expected = count;
        let mut guide = Vec::with_capacity(4);
        for _ in 0..4 {
            ensure!(rest.len() >= 4, "Missing subdivision count");
            let n = usize::try_from(u32::from_le_bytes(rest[..4].try_into()?))?;
            ensure!(
                n > 0 && n == expected && n <= rest.len() - 4,
                "Subdivision count mismatch"
            );
            let level = &rest[4..4 + n];
            expected = level.iter().map(|b| b.count_ones() as usize).sum();
            guide.push(level.to_vec());
            rest = &rest[n + 4..];
        }
        ensure!(
            rest.is_empty() && expected > 0,
            "Malformed subdivision guide"
        );
        Ok(guide)
    }
}
