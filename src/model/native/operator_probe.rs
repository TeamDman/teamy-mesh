//! Compare a compact, evenly spaced sample at each observed operation.
//! No parameters, activation arrays or hidden scratch are published.
use crate::reference::OPERATOR_COUNT;
use crate::reference::OPERATOR_SAMPLES;
use crate::reference::Operators;
use crate::reference::TraceMetrics;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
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
    pub observations: Vec<OperatorMeasurement>,
}

#[derive(Debug, Clone, Facet, PartialEq)]
pub struct OperatorMeasurement {
    pub step: usize,
    pub reference_batch: usize,
    pub image_slot: usize,
    pub elements: usize,
    pub reference_dtype: String,
    pub native_dtype: String,
    pub comparison: TraceMetrics,
}

pub(super) struct OperatorProbe {
    source: Operators,
    observations: RefCell<Vec<OperatorMeasurement>>,
    cancel: CancellationScope,
}

impl OperatorProbe {
    pub(super) fn open(
        root: &Path,
        conditioning: &Path,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let source = Operators::read(root, conditioning, cancel)?;
        Ok(Self {
            source,
            observations: RefCell::new(Vec::with_capacity(OPERATOR_COUNT)),
            cancel: cancel.clone(),
        })
    }

    pub(super) fn check_input(&self, actual: &str) -> Result<()> {
        ensure!(
            self.source.conditioning == actual,
            "Structure conditioning changed after validation"
        );
        Ok(())
    }

    pub(super) fn finish(self) -> Result<OperatorReport> {
        let observations = self.observations.into_inner();
        ensure!(
            observations.len() == OPERATOR_COUNT,
            "Incomplete native operator comparison"
        );
        Ok(OperatorReport {
            reference_glb_sha256: self.source.glb,
            reference_operators_sha256: self.source.digest,
            observations,
        })
    }
}

fn samples(value: &Tensor) -> Result<Vec<u8>> {
    let n = value.numel();
    ensure!(
        (1..=3 * 4096 * 1536).contains(&n),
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
        let Some(probe) = self.probe else {
            return Ok(());
        };
        probe.cancel.bail_if_cancelled()?;
        let mut entries = probe.observations.try_borrow_mut()?;
        let elements = value.numel();
        let row = probe.source.row(entries.len(), name, elements)?;
        ensure!(row.step == self.step, "Unexpected operator step for {name}");
        let dtype = match value.f_kind()? {
            Kind::Float => "f32",
            Kind::BFloat16 => "bf16",
            Kind::Half => "f16",
            other => return Err(eyre!("Unexpected activation dtype {other:?}")),
        };
        let comparison = TraceMetrics::dense(name, row.samples, &samples(value)?, &probe.cancel)?;
        entries.push(OperatorMeasurement {
            step: self.step,
            reference_batch: row.batch,
            image_slot: row.slot,
            elements,
            reference_dtype: row.dtype.into(),
            native_dtype: dtype.into(),
            comparison,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
