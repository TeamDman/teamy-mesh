use super::TensorInfo;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::path::Path;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

impl TensorInfo {
    pub(super) fn read(
        folder: &Path,
        name: &str,
        shape: &[i64],
        max_elements: usize,
        cancel: &CancellationScope,
    ) -> Result<(Self, Tensor)> {
        cancel.bail_if_cancelled()?;
        ensure!(
            cfg!(target_endian = "little"),
            "Raw tensors require little-endian storage"
        );
        ensure!(
            !name.is_empty() && name.bytes().all(|v| v.is_ascii_alphanumeric() || v == b'_'),
            "Invalid tensor name"
        );
        let json = file_io::read_limited(&folder.join(format!("{name}.json")), 4096, cancel)?;
        let info: Self = facet_json::from_slice(&json)?;
        ensure!(
            info.dtype == "torch.float32"
                && info.shape.len() == shape.len()
                && info
                    .shape
                    .iter()
                    .zip(shape)
                    .all(|(&n, &expected)| n > 0 && (expected == -1 || n == expected)),
            "Unexpected shape or dtype for {name}"
        );
        let count = info
            .shape
            .iter()
            .try_fold(1_usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
            .ok_or_else(|| eyre!("Overflow in {name} dimensions"))?;
        ensure!(
            count <= max_elements && count <= 128 * 1024 * 1024,
            "Excessive tensor size for {name}"
        );
        let data = file_io::read_limited(&folder.join(format!("{name}.bin")), count * 4, cancel)?;
        ensure!(
            data.len() == 4 * count && file_io::digest(&data, cancel)? == info.sha256,
            "Digest or length mismatch for {name}"
        );
        let values = Tensor::f_from_data_size(&data, &info.shape, Kind::Float)?;
        ensure!(
            values.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Nonfinite {name}"
        );
        Ok((info, values))
    }
}
