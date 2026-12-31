use super::super::Comparison;
use super::Observation;
use super::TensorInfo;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use std::fs;
use std::path::Path;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct Trace<'a> {
    output: Option<&'a Path>,
    reference: Option<&'a Path>,
    intermediates: bool,
    pub(super) rows: Vec<Observation>,
}
impl<'a> Trace<'a> {
    pub(super) fn open(
        output: Option<&'a Path>,
        reference: Option<&'a Path>,
        intermediates: bool,
    ) -> Result<Self> {
        if let Some(dir) = reference {
            ensure!(dir.is_dir(), "Expected a reference directory");
        }
        if let Some(dir) = output {
            ensure!(!dir.try_exists()?, "Select a new output directory");
            fs::create_dir_all(dir)?;
        }
        Ok(Self {
            output,
            reference,
            intermediates,
            rows: Vec::new(),
        })
    }
    #[cfg(mesh_cuda_warp)]
    pub(super) fn reference(&self) -> Option<&Path> {
        self.reference
    }
    #[cfg(mesh_cuda_warp)]
    pub(super) fn tracing(&self) -> bool {
        self.intermediates || self.reference.is_some()
    }
    #[cfg(mesh_cuda_warp)]
    pub(super) fn sample(
        &mut self,
        stage: &str,
        key: &str,
        value: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<()> {
        if !self.tracing() {
            return Ok(());
        }
        cancel.bail_if_cancelled()?;
        let dims = value.size();
        let width = *dims.last().ok_or_else(|| eyre::eyre!("Scalar trace row"))?;
        let flat = value.f_reshape([-1, width])?;
        let rows = flat.size2()?.0;
        let ids =
            Tensor::f_from_slice(&[0_i64, rows / 2, rows - 1])?.f_to_device(value.device())?;
        self.record(
            &format!("{stage}_{key}"),
            &flat.f_index_select(0, &ids)?,
            false,
            cancel,
        )
    }

    #[cfg(mesh_cuda_warp)]
    pub(super) fn output(
        &mut self,
        name: &str,
        tensor: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let reference = self.reference.take();
        let result = self.record(name, tensor, true, cancel);
        self.reference = reference;
        result
    }
    pub(super) fn record(
        &mut self,
        name: &str,
        tensor: &Tensor,
        final_output: bool,
        cancel: &CancellationScope,
    ) -> Result<()> {
        cancel.bail_if_cancelled()?;
        if !final_output && self.reference.is_none() && !self.intermediates {
            return Ok(());
        }
        ensure!(
            !name.is_empty() && name.bytes().all(|v| v.is_ascii_alphanumeric() || v == b'_'),
            "Invalid tensor name"
        );
        let value = tensor
            .f_to_device(Device::Cpu)?
            .f_to_kind(Kind::Float)?
            .f_contiguous()?;
        let count = value.numel();
        ensure!(
            count > 0 && count <= 128 * 1024 * 1024,
            "Unexpected tensor length"
        );
        let mut bytes = vec![0_u8; count * 4];
        value.f_copy_data_u8(&mut bytes, count)?;
        let info = TensorInfo {
            shape: value.size(),
            dtype: "torch.float32".into(),
            sha256: file_io::digest(&bytes, cancel)?,
        };
        let data_name = format!("{name}.bin");
        let metadata_name = format!("{name}.json");
        let comparison = if let Some(root) = self.reference {
            let raw = file_io::read_limited(&root.join(&metadata_name), 4096, cancel)?;
            let spec: TensorInfo = facet_json::from_slice(&raw)?;
            ensure!(
                spec.dtype == info.dtype && spec.shape == info.shape,
                "Incompatible {name} shape or dtype"
            );
            let reference = file_io::read_limited(&root.join(&data_name), bytes.len(), cancel)?;
            ensure!(
                file_io::digest(&reference, cancel)? == spec.sha256,
                "Reference {name} digest mismatch"
            );
            Some(Comparison::measure(&bytes, &reference, cancel)?)
        } else {
            ensure!(
                value.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
                "Nonfinite {name} value"
            );
            None
        };
        if let Some(dir) = self.output.filter(|_| self.intermediates || final_output) {
            file_io::write_new(&dir.join(&data_name), &bytes, cancel)?;
            file_io::write_new(
                &dir.join(&metadata_name),
                facet_json::to_string(&info)?.as_bytes(),
                cancel,
            )?;
        }
        self.rows.push(Observation {
            name: name.into(),
            tensor: info,
            comparison,
        });
        Ok(())
    }
}
