use super::ColorKey;
use facet::Facet;
use std::path::PathBuf;

/// Counts include only pixels whose alpha changed. PNG output fields are
/// populated after an explicit save to a new path.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct CutoutReport {
    pub source_sha256: String,
    pub dimensions: [u32; 2],
    pub settings: ColorKey,
    pub background: [u8; 3],
    pub removed_pixels: usize,
    pub softened_pixels: usize,
    pub usable: bool,
    pub output: Option<PathBuf>,
    pub output_sha256: Option<String>,
    pub output_bytes: Option<usize>,
}
