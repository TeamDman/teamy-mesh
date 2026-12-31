use super::TextureCache;
use facet::Facet;

/// Measured deferred-block traffic during one texture sampling pass.
/// Excludes initial checksum reads and the GPU-resident prefix. A byte
/// read from the checkpoint may already be in the operating system cache.
#[derive(Clone, Copy, Debug, Default, Facet, PartialEq, Eq)]
pub struct TextureTransfer {
    pub policy: TextureCache,
    /// FP32 checkpoint reads after authentication.
    pub file_read_bytes: u64,
    /// Cumulative BF16 uploads, including repeats.
    pub uploaded_bytes: u64,
    /// Peak logical BF16 payload retained across steps in host memory.
    pub peak_host_bytes: u64,
    pub block_hits: u32,
    /// All retained blocks dropped early in response to memory pressure.
    pub released: bool,
}

impl TextureTransfer {
    // All 28 pinned blocks have this size in BF16. Blocks 18..28 stream.
    pub(crate) const BLOCK_BYTES: u64 = 453_156_864;
    pub(crate) const STEP_BYTES: u64 = Self::BLOCK_BYTES * 10;

    pub(crate) fn valid(self, stage: &str) -> bool {
        let steps = self.uploaded_bytes / Self::STEP_BYTES;
        let held = self.peak_host_bytes / Self::BLOCK_BYTES;
        let hits = u64::from(self.block_hits);
        stage == "Kandinsky3D texture diffusion"
            && (1..=20).contains(&steps)
            && self.uploaded_bytes == steps * Self::STEP_BYTES
            && held <= 10
            && self.peak_host_bytes == held * Self::BLOCK_BYTES
            && hits <= held * (steps - 1)
            && self.file_read_bytes == 2 * (self.uploaded_bytes - hits * Self::BLOCK_BYTES)
            && (!self.released || held != 0)
            && (self.policy == TextureCache::Auto || held == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_actual_file_reads_and_repeated_uploads() {
        let stage = "Kandinsky3D texture diffusion";
        let bytes = TextureTransfer::STEP_BYTES;
        let mut t = TextureTransfer {
            uploaded_bytes: 20 * bytes,
            peak_host_bytes: bytes,
            file_read_bytes: 2 * bytes,
            block_hits: 190,
            ..TextureTransfer::default()
        };
        assert!(t.valid(stage));
        assert!(!t.valid("Texture"));
        t.block_hits = 191;
        assert!(!t.valid(stage));
        t.block_hits = 30;
        t.released = true;
        t.file_read_bytes = 34 * bytes;
        assert!(t.valid(stage));
        t.policy = TextureCache::Stream;
        assert!(!t.valid(stage));
        t.block_hits = 0;
        t.peak_host_bytes = 0;
        t.file_read_bytes = 40 * bytes;
        assert!(!t.valid(stage));
        t.released = false;
        assert!(t.valid(stage));
        t.file_read_bytes += 1;
        assert!(!t.valid(stage));
        t.uploaded_bytes = u64::MAX;
        assert!(!t.valid(stage));
    }
}
