use eyre::Result;
use eyre::ensure;
use facet::Facet;

/// One verified synthetic tensor from the isolated CUDA run. Floating
/// values are widened on the CPU after the reference stage has returned.
/// Grid files contain a binary mask in the original sparse row order.
#[derive(Debug, Clone, Facet, PartialEq, Eq)]
pub struct TracePart {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub size: usize,
    pub sha256: String,
    pub torch_version: String,
}
impl TracePart {
    pub(super) const MAX_BYTES: usize = 4_199_424 * 4;

    pub(super) fn check_frame(&self, length: Option<usize>) -> Result<()> {
        ensure!(
            (1..=Self::MAX_BYTES).contains(&self.size)
                && length == Some(self.size)
                && (1..=5).contains(&self.shape.len())
                && self.name.len() <= 32
                && self.dtype.len() <= 32
                && self.torch_version == "2.11.0+cu128"
                && self.sha256.len() == 64
                && self.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "Invalid synthetic reference frame"
        );
        Ok(())
    }
    /// Filename within a verified caddy capture. The private host writer
    /// independently checks the name against the requested fixed sequence.
    #[must_use]
    pub(super) fn filename(&self) -> String {
        let extension = if self.name == "cells"
            || self.name.starts_with("triangle-")
            || matches!(self.name.as_str(), "contour-corners" | "contour-voxels")
            || self.name.ends_with("-indices")
        {
            "u32"
        } else if self.name == "tet-sites" {
            "f64"
        } else if self.name.starts_with("occupancy-") || self.name.starts_with("guide-") {
            "u8"
        } else {
            "f32"
        };
        format!("{}.{extension}", self.name)
    }
}
