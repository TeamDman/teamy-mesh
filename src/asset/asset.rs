use super::Inspection;
use super::glb::Glb;
use crate::file_io as io;
use eyre::Result;
use image::RgbImage;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// A self-contained, static, indexed TRELLIS mesh with an opaque PBR material.
#[derive(Debug)]
pub struct Asset {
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
    #[must_use]
    pub fn maps(&self) -> [&RgbImage; 2] {
        [&self.base, &self.surface]
    }
}
