//! Digest paged activations in global row order without collecting a
//! second grid of features. Record only when the pinned reference matches.
use super::super::cuda_pass::CudaPass;
use crate::model::DecoderLayer;
use crate::reference::DecoderLayers;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use sha2::Digest;
use sha2::Sha256;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

#[derive(Default)]
struct DigestState {
    rows: usize,
    hash: Sha256,
}

impl DigestState {
    fn push(
        &mut self,
        tensor: &Tensor,
        width: usize,
        scratch: &mut Vec<u8>,
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let (rows, columns) = tensor.size2()?;
        ensure!(
            rows > 0 && usize::try_from(columns)? == width && tensor.f_kind()? == Kind::BFloat16,
            "Expected a BF16 decoder activation"
        );
        for tile in tensor.f_split(2_097_152 / columns, 0)? {
            cancel.bail_if_cancelled()?;
            if let Some(gpu) = pass {
                gpu.monitor(cancel)?;
            }
            let cpu = tile.f_to_device(Device::Cpu)?.f_contiguous()?;
            let length = cpu.numel();
            let size = length * 2;
            if scratch.len() < size {
                scratch.resize(size, 0);
            }
            cpu.f_copy_data_u8(&mut scratch[..size], length)?;
            for chunk in scratch[..size].chunks(256 * 1024) {
                cancel.bail_if_cancelled()?;
                self.hash.update(chunk);
            }
        }
        self.rows += usize::try_from(rows)?;
        Ok(())
    }
}

pub(super) struct LayerProbe {
    expected: DecoderLayers,
    slots: BTreeMap<String, usize>,
    states: RefCell<Vec<DigestState>>,
    scratch: RefCell<Vec<u8>>,
}
impl LayerProbe {
    pub(super) fn new(expected: DecoderLayers) -> Self {
        let slots = expected
            .0
            .iter()
            .enumerate()
            .map(|(index, row)| (row.label.clone(), index))
            .collect();
        let states = RefCell::new(expected.0.iter().map(|_| DigestState::default()).collect());
        Self {
            expected,
            slots,
            states,
            scratch: RefCell::default(),
        }
    }

    pub(super) fn record(
        &self,
        label: &str,
        tensor: &Tensor,
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let &index = self
            .slots
            .get(label)
            .ok_or_else(|| eyre!("Unrecognized decoder activation {label}"))?;
        self.states.try_borrow_mut()?[index].push(
            tensor,
            self.expected.0[index].width,
            &mut *self.scratch.try_borrow_mut()?,
            pass,
            cancel,
        )
    }

    pub(super) fn report(&self) -> Result<Vec<DecoderLayer>> {
        let states = self.states.try_borrow()?;
        self.expected
            .0
            .iter()
            .zip(states.iter())
            .map(|(expected, state)| -> Result<_> {
                ensure!(
                    state.rows > 0,
                    "Missing decoder observation for {}",
                    expected.label
                );
                let mut reference_sha256 = String::with_capacity(64);
                for byte in expected.digest {
                    write!(reference_sha256, "{byte:02x}")?;
                }
                let native_sha256 = format!("{:x}", state.hash.clone().finalize());
                let matches = state.rows == expected.rows && reference_sha256 == native_sha256;
                Ok(DecoderLayer {
                    label: expected.label.clone(),
                    reference_rows: expected.rows,
                    native_rows: state.rows,
                    columns: expected.width,
                    reference_sha256,
                    native_sha256,
                    matches,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn page_boundaries_do_not_change_the_digest() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let values = Tensor::f_arange(4101 * 7, (Kind::Float, Device::Cpu))?
                .f_sin()?
                .f_to_kind(Kind::BFloat16)?
                .f_reshape([-1, 7])?;
            let mut whole = DigestState::default();
            let mut tiled = DigestState::default();
            let mut scratch = Vec::new();
            whole.push(&values, 7, &mut scratch, None, &scope)?;
            for tile in values.f_split(2048, 0)? {
                tiled.push(&tile, 7, &mut scratch, None, &scope)?;
            }
            assert_eq!(whole.rows, 4101);
            assert_eq!(tiled.rows, 4101);
            assert_eq!(whole.hash.finalize(), tiled.hash.clone().finalize());
            let _ = tiled
                .push(&values, 6, &mut scratch, None, &scope)
                .expect_err("wrong width");
            let _ = tiled
                .push(
                    &values.f_to_kind(Kind::Float)?,
                    7,
                    &mut scratch,
                    None,
                    &scope,
                )
                .expect_err("wrong precision");
            scope.request_cancel("test");
            let _ = tiled
                .push(&values, 7, &mut scratch, None, &scope)
                .expect_err("cancelled");
            Ok(())
        })
    }
}
