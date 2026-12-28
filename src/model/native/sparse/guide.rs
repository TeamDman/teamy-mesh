use super::grid::Grid;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use sha2::Digest;
use sha2::Sha256;
use std::path::Path;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const MAGIC: &[u8; 8] = b"MSHDIV01";

#[derive(Debug, Default)]
pub(super) struct Guide(pub(super) Vec<Vec<u8>>);

impl Guide {
    pub(super) fn encode(&self, occupancy: &str) -> Result<Vec<u8>> {
        ensure!(
            self.0.len() == 4 && occupancy.len() == 64,
            "Invalid surface subdivision data"
        );
        let mut bytes = MAGIC.to_vec();
        bytes.extend(occupancy.as_bytes());
        for level in &self.0 {
            bytes.extend(u32::try_from(level.len())?.to_le_bytes());
            bytes.extend(level);
        }
        bytes.extend(Sha256::digest(&bytes));
        Ok(bytes)
    }

    pub(super) fn read(
        path: &Path,
        occupancy: &str,
        grid: &Grid,
        cancel: &CancellationScope,
    ) -> Result<(Self, String)> {
        let bytes = file_io::read_limited(path, 4 * 1024 * 1024, cancel)?;
        ensure!(
            bytes.len() >= 8 + 64 + 16 + 32
                && bytes.starts_with(MAGIC)
                && &bytes[8..72] == occupancy.as_bytes(),
            "Guide belongs to a different occupancy grid"
        );
        let (data, checksum) = bytes.split_at(bytes.len() - 32);
        ensure!(
            &*Sha256::digest(data) == checksum,
            "Damaged subdivision guide"
        );
        let mut rest = &data[72..];
        let mut expected = grid.xyz.len();
        let mut guide = Self::default();
        for _ in 0..4 {
            ensure!(rest.len() >= 4, "Missing subdivision count");
            let n = usize::try_from(u32::from_le_bytes(rest[..4].try_into()?))?;
            ensure!(
                n > 0 && n == expected && n <= rest.len() - 4,
                "Subdivision count mismatch"
            );
            let level = &rest[4..4 + n];
            expected = level.iter().map(|b| b.count_ones() as usize).sum();
            guide.0.push(level.to_vec());
            rest = &rest[n + 4..];
        }
        ensure!(
            rest.is_empty() && expected > 0,
            "Malformed subdivision guide"
        );
        Ok((guide, format!("{:x}", Sha256::digest(&bytes))))
    }

    pub(super) fn flags(logits: &Tensor, cancel: &CancellationScope) -> Result<Vec<u8>> {
        ensure!(
            logits.size2()?.1 == 8 && logits.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Invalid subdivision scores"
        );
        let mask = logits.f_gt(0)?.f_to_kind(Kind::Uint8)?.f_contiguous()?;
        let mut bits = vec![0_u8; mask.numel()];
        mask.f_copy_data_u8(&mut bits, mask.numel())?;
        let mut flags = Vec::with_capacity(bits.len() / 8);
        for (i, chunk) in bits.as_chunks::<8>().0.iter().enumerate() {
            if i % 4096 == 0 {
                cancel.bail_if_cancelled()?;
            }
            let packed = chunk
                .iter()
                .rev()
                .fold(0_u8, |value, flag| (value << 1) | flag);
            flags.push(packed);
        }
        Ok(flags)
    }
}
