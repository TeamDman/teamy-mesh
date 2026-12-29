//! A single convolution can keep one bounded read-only copy of the source
//! features on the device. Child indices and parent order are unchanged.
//! The cache never changes the model precision or the projection shape.
use super::super::cuda_pass::CudaPass;
use super::layer_probe::LayerProbe;
use crate::model::DecodeTarget;
use crate::model::DecoderBatch;
use eyre::Result;
use eyre::ensure;
use std::cell::Cell;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Placement {
    Device,
    Paged,
    Cached,
}

#[derive(Default)]
pub(super) struct Access<'a> {
    pub(super) gpu: Option<&'a CudaPass>,
    pub(super) probe: Option<LayerProbe>,
    pub(super) batch: Option<DecoderBatch>,
    budget: Option<usize>,
    peak: Cell<usize>,
}

impl<'a> Access<'a> {
    pub(super) fn new(gpu: &'a CudaPass, target: DecodeTarget, placement: Placement) -> Self {
        Self {
            gpu: Some(gpu),
            probe: None,
            batch: None,
            budget: (placement == Placement::Cached).then(|| target.source_limit()),
            peak: Cell::new(0),
        }
    }
    fn fits(&self, elements: usize, bytes_per_element: usize) -> bool {
        self.budget.is_some_and(|limit| {
            matches!(bytes_per_element, 2 | 4)
                && elements > 0
                && elements <= limit / bytes_per_element
        })
    }

    pub(super) fn gather_rows(&self, channels: i64, ordinary: i64) -> Result<i64> {
        if self.batch.is_some() {
            ensure!(
                matches!(channels, 64 | 128 | 256 | 512 | 1024),
                "Unexpected BF16 decoder width"
            );
            Ok(DecoderBatch::gather_rows(channels))
        } else {
            Ok(ordinary)
        }
    }

    pub(super) fn record(
        &self,
        label: &str,
        name: &str,
        values: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<()> {
        if let Some(probe) = &self.probe {
            if label.is_empty() {
                probe.record(name, values, self.gpu, cancel)?;
            } else {
                probe.record(&format!("{label}.{name}"), values, self.gpu, cancel)?;
            }
        }
        Ok(())
    }

    pub(super) fn cached_bytes(&self) -> Option<usize> {
        self.budget.map(|_| self.peak.get())
    }

    /// Copy the compact source once instead of transferring each expanded
    /// neighborhood. Every projection still sees exactly its original rows.
    pub(super) fn source(&self, features: &Tensor, cancel: &CancellationScope) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        let kind = features.f_kind()?;
        let bytes = kind.elt_size_in_bytes();
        if self.fits(features.numel(), bytes)
            && let Some(gpu) = self.gpu
        {
            ensure!(
                features.device() == Device::Cpu && matches!(kind, Kind::BFloat16 | Kind::Float),
                "A cached convolution requires host bfloat16 or float32 features"
            );
            gpu.block(cancel)?;
            let copy = features.f_to_device(Device::Cuda(0))?;
            self.peak.set(self.peak.get().max(features.numel() * bytes));
            cancel.bail_if_cancelled()?;
            return Ok(copy);
        }
        Ok(features.f_to_device(features.device())?)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn source_copy_limits_are_per_stage_and_never_rounded_up() {
        for (stage, limit) in [
            (DecodeTarget::Cascade, 64),
            (DecodeTarget::Surface, 448),
            (DecodeTarget::Texture, 448),
        ] {
            let access = Access {
                budget: Some(stage.source_limit()),
                ..Access::default()
            };
            let values = limit << 19;
            assert!(access.fits(values, 2));
            assert!(access.fits(values / 2, 4));
            assert!(!access.fits(values / 2 + 1, 4));
            assert!(!access.fits(values, 0));
            assert!(!access.fits(0, 2));
            assert!(!access.fits(values + 1, 2));
            assert!(!access.fits(usize::MAX, 2));
            assert_eq!(access.cached_bytes(), Some(0));
        }
        assert_eq!(Access::default().cached_bytes(), None);
        assert!(!Access::default().fits(1, 2));
    }

    #[test]
    fn cpu_transfer_preserves_exact_values_and_observes_cancellation() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let source = Tensor::f_from_slice(&[1_i32, 2, 3, 4])?;
            let access = Access::default();
            assert!(access.source(&source, &scope)?.f_equal(&source)?);
            scope.request_cancel("test");
            let _ = access.source(&source, &scope).expect_err("cancelled pass");
            Ok(())
        })
    }
}
