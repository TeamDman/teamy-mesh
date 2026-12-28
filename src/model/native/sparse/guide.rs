use super::grid::Grid;
use crate::file_io;
use crate::model::DecodeReport;
use crate::model::decode_report::GUIDE_MAGIC;
use eyre::Result;
use eyre::ensure;
use sha2::Digest;
use sha2::Sha256;
use std::path::Path;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

#[derive(Debug, Default)]
pub(super) struct Guide(pub(super) Vec<Vec<u8>>);

impl Guide {
    pub(super) fn encode(&self, occupancy: &str) -> Result<Vec<u8>> {
        ensure!(
            self.0.len() == 4 && occupancy.len() == 64,
            "Invalid surface subdivision data"
        );
        let mut bytes = GUIDE_MAGIC.to_vec();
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
        let guide = Self(DecodeReport::subdivisions(
            &bytes,
            occupancy,
            grid.xyz.len(),
        )?);
        Ok((guide, format!("{:x}", Sha256::digest(&bytes))))
    }

    pub(super) fn flags(logits: &Tensor, cancel: &CancellationScope) -> Result<Vec<u8>> {
        ensure!(
            logits.size2()?.1 == 8 && logits.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Invalid subdivision scores"
        );
        let mask = logits
            .f_gt(0)?
            .f_to_kind(Kind::Uint8)?
            .f_contiguous()?
            .f_to_device(Device::Cpu)?;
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
