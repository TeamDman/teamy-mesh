use super::comparison::values;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use std::fmt;
use std::path::Path;
use teamy_cancellation::CancellationScope;

const BYTES: usize = 8 * 16 * 16 * 16 * 4;

/// One NCDHW structure sample. The reference discards channels 8 through 31.
pub struct StructureLatent {
    pub(super) data: Vec<u8>,
}
impl fmt::Debug for StructureLatent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructureLatent")
            .field("bytes", &self.data.len())
            .finish_non_exhaustive()
    }
}
impl StructureLatent {
    /// Deterministic, exactly representable nonuniform input for CPU regression tests only.
    #[must_use]
    pub fn fixture() -> Self {
        let mut data = Vec::with_capacity(BYTES);
        for index in 0_u32..32_768 {
            let code = ((index * 17 + 101) ^ ((index >> 4) * 727)) % 2048;
            let value = (f32::from(u16::try_from(code).unwrap_or_default()) - 1024.0) / 1024.0;
            data.extend(value.to_le_bytes());
        }
        Self { data }
    }
    /// # Errors
    /// Accepts a single little-endian float32 volume shaped [1,8,16,16,16] or [1,32,16,16,16].
    pub fn from_bytes(mut data: Vec<u8>) -> Result<Self> {
        ensure!(
            data.len() == BYTES || data.len() == 4 * BYTES,
            "Expected 8 or 32 channels of 16³ float32 samples"
        );
        ensure!(
            values(&data).all(f64::is_finite),
            "Non-finite structure sample"
        );
        data.truncate(BYTES);
        Ok(Self { data })
    }
    /// # Errors
    /// Rejects malformed samples, missing files and cancellation.
    pub fn open(path: &Path, cancel: &CancellationScope) -> Result<Self> {
        Self::from_bytes(file_io::read_limited(path, BYTES * 4, cancel)?)
    }
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }
}
#[cfg(test)]
mod tests {
    use super::StructureLatent;
    use eyre::Result;
    #[test]
    fn discards_only_the_padded_channels() -> Result<()> {
        let data = StructureLatent::fixture();
        assert_eq!(data.bytes().len(), 131_072);
        let mut padded = data.bytes().to_owned();
        padded.resize(524_288, 0xFF);
        let _ = StructureLatent::from_bytes(padded.clone()).expect_err("non-finite padded channel");
        padded[131_072..].fill(0);
        assert_eq!(StructureLatent::from_bytes(padded)?.bytes(), data.bytes());
        let mut bad = data.bytes().to_owned();
        bad[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        let _ = StructureLatent::from_bytes(bad).expect_err("non-finite feature");
        let _ = StructureLatent::from_bytes(vec![0; 32768]).expect_err("wrong input size");
        Ok(())
    }
}
