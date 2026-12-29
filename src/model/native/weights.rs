use super::cuda_pass::CudaPass;
use super::projection::Projection;
use super::session_weights;
use crate::model::Role;
use crate::model::TensorInfo;
use crate::model::WeightReport;
use crate::model::index::Index;
use crate::sdk::Configuration;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::collections::HashMap;
use std::time::Duration;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct Weights {
    pub(super) report: WeightReport,
    pub(super) tensors: HashMap<String, Tensor>,
}

impl Weights {
    pub(super) fn load_on(
        config: &Configuration,
        role: Role,
        prefix: &str,
        mut observe: impl FnMut(&Progress),
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        if pass.is_none() {
            super::require_cpu()?;
        }
        ensure!(
            cfg!(target_endian = "little"),
            "Native weights require a little-endian host"
        );
        let index = Index::open(config, role, cancel)?;
        let mut tensors = HashMap::new();
        let kind = match role {
            Role::Dino => Kind::Float,
            _ => Kind::BFloat16,
        };
        let mut accept = |info: &TensorInfo, bytes: &[u8]| -> Result<()> {
            let Some(name) = info.name.strip_prefix(prefix) else {
                return Ok(());
            };
            if role == Role::Turbo && prefix.is_empty() && tensors.len().is_multiple_of(32) {
                session_weights::check_read_memory()?;
            }
            let dims = info
                .shape
                .iter()
                .copied()
                .map(i64::try_from)
                .collect::<Result<Vec<_>, _>>()?;
            // tch accepts arbitrary byte slices. Check the copy length before crossing FFI.
            let len = info
                .shape
                .iter()
                .try_fold(kind.elt_size_in_bytes(), |size, &d| size.checked_mul(d));
            ensure!(
                len == Some(bytes.len()) && !bytes.is_empty(),
                "Invalid native tensor size for {name}"
            );
            let tensor = Tensor::f_from_data_size(bytes, &dims, kind)?;
            ensure!(
                tensors.insert(name.to_owned(), tensor).is_none(),
                "Duplicate tensor {name}"
            );
            Ok(())
        };
        // Verification may read a long unselected prefix. Monitor on the
        // timed stream callbacks as well as on device transfers.
        let mut interrupted = None;
        let mut guarded = |event: &Progress| {
            if let Some(gpu) = pass
                && !cancel.is_cancelled()
                && let Err(error) = gpu.monitor(cancel)
            {
                interrupted = Some(error);
                cancel.request_cancel("CUDA admission changed during parameter verification");
                return;
            }
            observe(event);
        };
        let read = index.stream(cancel, &mut guarded, prefix, Some(&mut accept));
        if let Some(error) = interrupted {
            return Err(error);
        }
        let report = read?;
        ensure!(!tensors.is_empty(), "No parameters under {prefix}");
        Ok(Self { report, tensors })
    }

    /// Match the reference's FP16 parameter storage and FP32 manual casts
    /// without introducing slower CPU half-precision arithmetic.
    pub(super) fn round_encoder(&mut self, cancel: &CancellationScope) -> Result<()> {
        ensure!(self.report.role == Role::Dino, "Expected DINO parameters");
        for tensor in self.tensors.values_mut() {
            cancel.bail_if_cancelled()?;
            *tensor = tensor.f_to_kind(Kind::Half)?.f_to_kind(Kind::Float)?;
        }
        Ok(())
    }

    fn tensor_bytes(t: &Tensor) -> Result<u64> {
        Ok(u64::try_from(
            t.numel()
                .checked_mul(t.f_kind()?.elt_size_in_bytes())
                .ok_or_else(|| eyre!("Tensor payload overflow"))?,
        )?)
    }

    pub(super) fn payload_bytes(&self) -> Result<u64> {
        self.tensors.values().try_fold(0u64, |sum, t| {
            sum.checked_add(Self::tensor_bytes(t)?)
                .ok_or_else(|| eyre!("Parameter size overflow"))
        })
    }

    pub(super) fn move_to_cuda(
        &mut self,
        pass: &mut CudaPass,
        cancel: &CancellationScope,
    ) -> Result<()> {
        self.upload(pass, false, |_| {}, cancel)?;
        Ok(())
    }

    pub(super) fn upload(
        &mut self,
        pass: &mut CudaPass,
        cached: bool,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<u64> {
        cancel.bail_if_cancelled()?;
        let started = Instant::now();
        let total = self.payload_bytes()?;
        let mut progress = Progress {
            phase: if cached {
                "Uploading verified host parameters"
            } else {
                "Uploading parameters"
            }
            .into(),
            bytes_total: Some(total),
            items_total: Some(u64::try_from(self.tensors.len())?),
            eta_basis: EtaBasis::Bytes,
            ..Progress::default()
        };
        observe(&progress);
        let mut last = started;
        for (i, tensor) in self.tensors.values_mut().enumerate() {
            cancel.bail_if_cancelled()?;
            if i.is_multiple_of(32) {
                pass.monitor(cancel)?;
            }
            let bytes = Self::tensor_bytes(tensor)?;
            *tensor = tensor.f_to_device(Device::Cuda(0))?;
            progress.items_done += 1;
            progress.bytes_done += bytes;
            if last.elapsed() >= Duration::from_millis(250) {
                progress.measure(started.elapsed());
                observe(&progress);
                last = Instant::now();
            }
        }
        pass.block(cancel)?;
        ensure!(
            progress.bytes_done == total,
            "Incomplete device parameter transfer"
        );
        progress.measure(started.elapsed());
        observe(&progress);
        Ok(total)
    }

    pub(super) fn len(&self) -> usize {
        self.tensors.len()
    }

    pub(super) fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| eyre!("Missing model parameter {name}"))
    }

    pub(super) fn linear(&self, x: &Tensor, name: &str, bias: bool) -> Result<Tensor> {
        Projection::new(self, name, bias, x.f_kind()?)?.apply(x)
    }
}

#[cfg(test)]
impl Weights {
    pub(super) fn synthetic(tensors: HashMap<String, Tensor>) -> Self {
        Self {
            report: WeightReport {
                role: Role::Turbo,
                repository: String::new(),
                revision: String::new(),
                expected_sha256: String::new(),
                verified_sha256: None,
                file_bytes: 0,
                header_bytes: 0,
                tensors: tensors.len(),
                elements: 0,
                dtype: "BF16".into(),
                selected: Vec::new(),
                progress: Progress::default(),
            },
            tensors,
        }
    }
}
