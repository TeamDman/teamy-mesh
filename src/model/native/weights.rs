use super::projection::Projection;
use crate::model::Role;
use crate::model::TensorInfo;
use crate::model::WeightReport;
use crate::model::index::Index;
use crate::sdk::Configuration;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::collections::HashMap;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct Weights {
    pub(super) report: WeightReport,
    tensors: HashMap<String, Tensor>,
}

impl Weights {
    pub(super) fn load(
        config: &Configuration,
        role: Role,
        prefix: &str,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        super::require_cpu()?;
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
        let report = index.stream(cancel, &mut observe, prefix, Some(&mut accept))?;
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
