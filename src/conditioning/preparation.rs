use facet::Facet;
use std::path::PathBuf;

/// The source digest covers the original PNG. The result digest covers uncompressed
/// RGB8 in row-major order. Crop coordinates are in the reduced scene, right and bottom exclusive.
#[derive(Clone, Debug, PartialEq, Eq, Facet)]
pub struct Preparation {
    pub source_sha256: String,
    pub source_size: [u32; 2],
    pub scene_size: [u32; 2],
    pub crop: [i32; 4],
    pub inverted: bool,
    pub recovery: bool,
    pub resolution: u32,
    pub pixel_sha256: String,
    pub output: Option<PathBuf>,
}
