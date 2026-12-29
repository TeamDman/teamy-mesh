//! Compare a compact, evenly spaced sample at each observed operation.
//! No parameters, activation arrays or hidden scratch are published.
use crate::model::Stage;
use crate::reference::OPERATOR_SAMPLES;
use crate::reference::Operators;
use crate::reference::TraceMetrics;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use sha2::Digest;
use sha2::Sha256;
use std::cell::RefCell;
use std::path::Path;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

#[derive(Debug, Clone, Facet, PartialEq)]
pub struct OperatorReport {
    pub reference_glb_sha256: String,
    pub reference_operators_sha256: String,
    pub flash_available: bool,
    pub flash_enabled: bool,
    pub observations: Vec<OperatorMeasurement>,
}

#[derive(Debug, Clone, Facet, PartialEq)]
pub struct ProjectionTrial {
    pub rows: i64,
    pub activation_equal: bool,
    pub comparison: TraceMetrics,
}

#[derive(Debug, Clone, Facet, PartialEq)]
pub struct WarpTrial {
    pub mode: i32,
    pub activation_equal: bool,
    pub comparison: TraceMetrics,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttentionStudy {
    Off,
    Online,
    Warp,
}

#[derive(Debug, Clone, Facet, PartialEq)]
pub struct AttentionTrial {
    pub tile: i64,
    pub reverse: bool,
    pub activation_equal: bool,
    pub comparison: TraceMetrics,
}

#[derive(Debug, Clone, Facet, PartialEq)]
pub struct OperatorMeasurement {
    pub step: usize,
    pub reference_batch: usize,
    pub image_slot: usize,
    pub elements: usize,
    pub reference_dtype: String,
    pub native_dtype: String,
    /// Recorded for explicitly selected full-query CUDA attention.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub attention_backend: Option<String>,
    /// Complete image-branch activation in its original data type and logical order.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub activation_equal: Option<bool>,
    /// Selection at the reference `PyTorch` SDPA boundary, if reached.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub reference_attention_backend: Option<String>,
    /// Reference and native SDPA inputs in `[query, key, value]` order.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub attention_inputs_equal: Option<[bool; 3]>,
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub attention_trials: Option<Vec<AttentionTrial>>,
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub warp_trials: Option<Vec<WarpTrial>>,
    /// Same projection on zero-padded, fixed-size pages with the original input.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub projection_trials: Option<Vec<ProjectionTrial>>,
    pub comparison: TraceMetrics,
}

pub(super) struct OperatorProbe {
    source: Operators,
    study: AttentionStudy,
    observations: RefCell<Vec<OperatorMeasurement>>,
    cancel: CancellationScope,
}

impl OperatorProbe {
    pub(super) fn open(
        root: &Path,
        conditioning: &Path,
        stage: Stage,
        study: AttentionStudy,
        use_warp: bool,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let source = Operators::read(root, conditioning, stage, cancel)?;
        if (use_warp && stage == Stage::Structure) || study != AttentionStudy::Off {
            let attention = source.row(11, "self-heads", 4096 * 1536)?;
            ensure!(
                attention.dtype == "bf16"
                    && attention.activation.is_some()
                    && attention
                        .attention
                        .as_ref()
                        .is_some_and(|(kind, _)| *kind == "flash"),
                "Use a complete bfloat16 Flash Attention reference with operand digests"
            );
        }
        Ok(Self {
            observations: RefCell::new(Vec::with_capacity(source.len())),
            source,
            study,
            cancel: cancel.clone(),
        })
    }

    pub(super) fn check_input(&self, actual: &str) -> Result<()> {
        ensure!(
            self.source.conditioning == actual,
            "Conditioning changed after validation"
        );
        Ok(())
    }

    pub(super) fn finish(self) -> Result<OperatorReport> {
        let observations = self.observations.into_inner();
        ensure!(
            observations.len() == self.source.len(),
            "Incomplete native operator comparison"
        );
        let (flash_available, flash_enabled) = super::cuda_pass::flash_capabilities()?;
        Ok(OperatorReport {
            flash_available,
            flash_enabled,
            reference_glb_sha256: self.source.glb,
            reference_operators_sha256: self.source.digest,
            observations,
        })
    }
}

fn tensor_digest(value: &Tensor, cancel: &CancellationScope) -> Result<[u8; 32]> {
    cancel.bail_if_cancelled()?;
    let n = value.numel();
    ensure!(
        (1..=3 * 13_469 * 1536).contains(&n),
        "Invalid activation length"
    );
    let cpu = value.f_to_device(Device::Cpu)?.f_contiguous()?;
    let mut bytes = vec![0; n * cpu.f_kind()?.elt_size_in_bytes()];
    cpu.f_copy_data_u8(&mut bytes, n)?;
    let mut hash = Sha256::new();
    for part in bytes.chunks(256 * 1024) {
        cancel.bail_if_cancelled()?;
        hash.update(part);
    }
    Ok(hash.finalize().into())
}

fn samples(value: &Tensor) -> Result<Vec<u8>> {
    let n = value.numel();
    ensure!(
        (1..=3 * 13_469 * 1536).contains(&n),
        "Unexpected observation size"
    );
    // Match the CPU indexing in the isolated probe exactly, including both
    // endpoints. Repeated indices are intentional for the short time vector.
    let indices = (0..OPERATOR_SAMPLES)
        .map(|i| i64::try_from(i * (n - 1) / (OPERATOR_SAMPLES - 1)))
        .collect::<Result<Vec<_>, _>>()?;
    let cpu = value.f_to_device(Device::Cpu)?.f_reshape([-1])?;
    let sample = cpu
        .f_index_select(0, &Tensor::f_from_slice(&indices)?)?
        .f_to_kind(Kind::Float)?;
    let mut data = vec![0u8; OPERATOR_SAMPLES * 4];
    sample.f_copy_data_u8(&mut data, OPERATOR_SAMPLES)?;
    Ok(data)
}

/// None through the normal worker path, all negative branches, and all
/// intermediate operations outside the explicitly requested first pass.
#[derive(Clone, Copy, Default)]
pub(super) struct Recorder<'a> {
    probe: Option<&'a OperatorProbe>,
    step: usize,
}
impl<'a> Recorder<'a> {
    pub(super) fn image(probe: Option<&'a OperatorProbe>, step: usize) -> Self {
        Self { probe, step }
    }
    pub(super) fn only(self, enabled: bool) -> Self {
        if enabled { self } else { Self::default() }
    }
    #[cfg(mesh_cuda_warp)]
    pub(super) fn observing(self) -> bool {
        self.probe.is_some()
    }

    /// Investigate projection shape only after both halves of the observation
    /// have been recorded. Never alter a running trajectory with a trial.
    #[cfg(mesh_cuda_warp)]
    pub(super) fn projections(self, mut project: impl FnMut(i64) -> Result<Tensor>) -> Result<()> {
        let Some(probe) = self.probe else {
            return Ok(());
        };
        let mut entries = probe.observations.try_borrow_mut()?;
        let count = entries.len();
        let [.., input, output] = entries.as_mut_slice() else {
            return Err(eyre!("Missing projection observations"));
        };
        ensure!(
            self.step == 1
                && matches!(
                    (
                        input.comparison.name.as_str(),
                        output.comparison.name.as_str()
                    ),
                    ("mlp-input", "mlp-output") | ("final-norm", "velocity")
                )
                && output.native_dtype == "bf16",
            "Unexpected projection observation order"
        );
        if input.activation_equal != Some(true) || output.activation_equal != Some(false) {
            return Ok(());
        }
        let name = output.comparison.name.as_str();
        let row = probe.source.row(count - 1, name, output.elements)?;
        let expected = row
            .activation
            .ok_or_else(|| eyre!("Missing projection digest"))?;
        let mut trials = Vec::new();
        for rows in [
            512, 1024, 2048, 3072, 3279, 3280, 4096, 4097, 5120, 5277, 6144, 6720, 6734, 6735,
            7168, 7680, 8191, 8192,
        ] {
            probe.cancel.bail_if_cancelled()?;
            let projected = project(rows)?;
            ensure!(
                projected.numel() == output.elements
                    && projected.device() == Device::Cpu
                    && projected.f_kind()? == Kind::BFloat16,
                "Unexpected projection output"
            );
            trials.push(ProjectionTrial {
                rows,
                activation_equal: tensor_digest(&projected, &probe.cancel)? == expected,
                comparison: TraceMetrics::dense(
                    name,
                    row.samples,
                    &samples(&projected)?,
                    &probe.cancel,
                )?,
            });
        }
        output.projection_trials = Some(trials);
        Ok(())
    }

    pub(super) fn first(self) -> Self {
        self.only(self.step == 1)
    }
    pub(super) fn block(self, index: u64, value: &Tensor) -> Result<()> {
        if self.step == 1 && self.probe.is_some() {
            self.record(&format!("block-{index:02}"), value)?;
        }
        Ok(())
    }
    pub(super) fn record(self, name: &str, value: &Tensor) -> Result<()> {
        self.record_with_backend(name, value, None, None)
    }

    pub(super) fn record_with_backend(
        self,
        name: &str,
        value: &Tensor,
        backend: Option<&str>,
        operands: Option<[&Tensor; 3]>,
    ) -> Result<()> {
        let Some(probe) = self.probe else {
            return Ok(());
        };
        probe.cancel.bail_if_cancelled()?;
        let mut entries = probe.observations.try_borrow_mut()?;
        let batch = usize::try_from(
            *value
                .size()
                .first()
                .ok_or_else(|| eyre!("Expected batched activation"))?,
        )?;
        ensure!(matches!(batch, 1 | 2), "Invalid native batch");
        let elements = value.numel() / batch;
        let row = probe.source.row(entries.len(), name, elements)?;
        ensure!(row.step == self.step, "Unexpected operator step for {name}");
        let dtype = match value.f_kind()? {
            Kind::Float => "f32",
            Kind::BFloat16 => "bf16",
            Kind::Half => "f16",
            other => return Err(eyre!("Unexpected activation dtype {other:?}")),
        };
        let observed = if batch == 2 {
            ensure!(
                row.batch == 2 && row.slot == 1,
                "Unexpected guided branch order"
            );
            value.f_narrow(0, 1, 1)?
        } else {
            value.shallow_clone()
        };
        let cpu = observed.f_to_device(Device::Cpu)?.f_contiguous()?;
        let comparison = TraceMetrics::dense(name, row.samples, &samples(&cpu)?, &probe.cancel)?;
        let activation_equal = if let Some(expected) = row.activation {
            Some(dtype == row.dtype && tensor_digest(&cpu, &probe.cancel)? == expected)
        } else {
            None
        };
        let mut reference_attention_backend = None;
        let mut attention_inputs_equal = None;
        if let Some((choice, digests)) = row.attention {
            let inputs = operands.ok_or_else(|| eyre!("Missing native attention operands"))?;
            let mut matches = [false; 3];
            for (index, input) in inputs.iter().enumerate() {
                ensure!(
                    usize::try_from(input.size4()?.0)? == batch,
                    "Attention input batch mismatch"
                );
                let image = input.f_select(0, i64::try_from(batch - 1)?)?;
                matches[index] = dtype == row.dtype
                    && input.f_kind()? == value.f_kind()?
                    && tensor_digest(&image, &probe.cancel)? == digests[index];
            }
            reference_attention_backend = Some(choice.to_owned());
            attention_inputs_equal = Some(matches);
        }
        let mut attention_trials = None;
        let mut warp_trials = None;
        if name == "self-heads" && probe.study != AttentionStudy::Off {
            ensure!(
                batch == 2 && attention_inputs_equal == Some([true; 3]),
                "Study requires three identical self-attention inputs"
            );
            let inputs = operands.ok_or_else(|| eyre!("Missing attention inputs"))?;
            let expected = row
                .activation
                .ok_or_else(|| eyre!("Missing attention digest"))?;
            if probe.study == AttentionStudy::Online {
                attention_trials = Some(trials(inputs, expected, row.samples, &probe.cancel)?);
            } else {
                warp_trials = Some(test_warp(inputs, expected, row.samples, &probe.cancel)?);
            }
        }
        entries.push(OperatorMeasurement {
            step: self.step,
            reference_batch: row.batch,
            image_slot: row.slot,
            elements,
            reference_dtype: row.dtype.into(),
            native_dtype: dtype.into(),
            attention_backend: backend.map(str::to_owned),
            activation_equal,
            reference_attention_backend,
            attention_inputs_equal,
            attention_trials,
            warp_trials,
            projection_trials: None,
            comparison,
        });
        Ok(())
    }
}

/// The verified image branch is slot 1. Never substitute a candidate into
/// the trajectory. Every comparison uses the same keys, values and queries.
fn trials(
    [q, k, v]: [&Tensor; 3],
    expected: [u8; 32],
    reference: &[u8],
    cancel: &CancellationScope,
) -> Result<Vec<AttentionTrial>> {
    let q = q.f_select(0, 1)?;
    let k = k.f_select(0, 1)?;
    let v = v.f_select(0, 1)?;
    let mut results = Vec::with_capacity(6);
    for tile in [32, 64, 128] {
        for reverse in [false, true] {
            cancel.bail_if_cancelled()?;
            let values = super::online_attention::online(&q, &k, &v, tile, reverse, cancel)?;
            let logical = values
                .f_transpose(0, 1)?
                .f_to_device(Device::Cpu)?
                .f_contiguous()?;
            let comparison =
                TraceMetrics::dense("self-heads", reference, &samples(&logical)?, cancel)?;
            results.push(AttentionTrial {
                tile,
                reverse,
                comparison,
                activation_equal: tensor_digest(&logical, cancel)? == expected,
            });
        }
    }
    Ok(results)
}

#[cfg(not(mesh_cuda_warp))]
fn test_warp(
    _: [&Tensor; 3],
    _: [u8; 32],
    _: &[u8],
    _: &CancellationScope,
) -> Result<Vec<WarpTrial>> {
    eyre::bail!("Optional sm_89 attention kernel was not built");
}

#[cfg(mesh_cuda_warp)]
fn test_warp(
    [q, k, v]: [&Tensor; 3],
    expected: [u8; 32],
    reference: &[u8],
    cancel: &CancellationScope,
) -> Result<Vec<WarpTrial>> {
    let kernel = super::warp::Warp::open(cancel)?;
    kernel.verify(cancel)?;
    let query = q.f_narrow(0, 1, 1)?;
    let key = k.f_narrow(0, 1, 1)?;
    let value = v.f_narrow(0, 1, 1)?;
    let mut results = Vec::with_capacity(64);
    for mode in 0..64 {
        cancel.bail_if_cancelled()?;
        let output = kernel.run([&query, &key, &value], mode, cancel)?;
        let logical = output
            .f_transpose(1, 2)?
            .f_to_device(Device::Cpu)?
            .f_contiguous()?;
        let comparison = TraceMetrics::dense("self-heads", reference, &samples(&logical)?, cancel)?;
        results.push(WarpTrial {
            mode,
            comparison,
            activation_equal: tensor_digest(&logical, cancel)? == expected,
        });
    }
    kernel.close()?;
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_digest_uses_logical_image_order_and_original_bfloat16_bytes() -> Result<()> {
        teamy_cancellation::CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let values = Tensor::f_from_slice(&[1.0_f32, 2.0, 3.0, -0.0])?
                .f_to_kind(Kind::BFloat16)?
                .f_view([2, 2])?
                .f_transpose(0, 1)?;
            let bytes = [0x3f80_u16, 0x4040, 0x4000, 0x8000].map(u16::to_le_bytes);
            let expected: [u8; 32] = Sha256::digest(bytes.as_flattened()).into();
            assert_eq!(tensor_digest(&values, &cancel)?, expected);
            assert_ne!(
                tensor_digest(&values.f_to_kind(Kind::Float)?, &cancel)?,
                expected
            );
            cancel.request_cancel("test");
            let _ =
                tensor_digest(&values, &cancel).expect_err("Observe cancellation while hashing");
            Ok(())
        })
    }

    #[test]
    fn projections_use_logical_row_order_include_endpoints_and_widen_after_gather() -> Result<()> {
        let source = Tensor::f_arange(256, (Kind::Float, Device::Cpu))?
            .f_view([16, 16])?
            .f_transpose(0, 1)?;
        for kind in [Kind::Float, Kind::BFloat16] {
            let bytes = samples(&source.f_to_kind(kind)?)?;
            for (i, &actual) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let row = i * 255 / 1023;
                let expected = u16::try_from((row % 16) * 16 + row / 16)?;
                assert_eq!(actual, f32::from(expected).to_le_bytes());
            }
        }
        Ok(())
    }
}
