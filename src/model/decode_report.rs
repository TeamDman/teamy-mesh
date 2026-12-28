use crate::model::DecodeTarget;
use crate::model::Precision;
use crate::model::WeightReport;
use crate::sdk::Progress;
use facet::Facet;
use std::collections::BTreeMap;
use std::path::PathBuf;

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
}

impl DecodeReport {
    // The tiled final pass stores a compact geometry/material record per
    // child instead of allocating a second feature grid and neighbor table.
    pub(crate) const MAX_OUTPUT_CELLS: usize = 4_194_304;
    pub(crate) const MAX_RAW_TRIANGLES: usize = 8_000_000;
}
