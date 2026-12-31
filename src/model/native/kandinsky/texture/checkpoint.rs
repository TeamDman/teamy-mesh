use super::super::TensorInfo;
use super::TextureRequest;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::fs;
use std::path::Path;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// Each checkpoint describes the full image condition and control sheet,
/// including independent random streams. Never resume on a different seed.
#[derive(Debug, Facet, PartialEq, Eq)]
pub(super) struct Checkpoint {
    version: u16,
    seed: u32,
    model_input: String,
    image_condition: String,
    pub(super) step: u16,
    state: String,
}

impl Checkpoint {
    pub(super) fn new(
        request: &TextureRequest<'_>,
        input: TensorInfo,
        condition: TensorInfo,
    ) -> Self {
        Self {
            version: 1,
            seed: request.seed,
            model_input: input.sha256,
            image_condition: condition.sha256,
            step: 0,
            state: String::new(),
        }
    }

    pub(super) fn read(
        &mut self,
        dir: &Path,
        until: u16,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let raw = file_io::read_limited(&dir.join("checkpoint.json"), 4096, cancel)?;
        let saved: Self = facet_json::from_slice(&raw)?;
        ensure!(
            saved.step > 0 && saved.step < until,
            "Texture checkpoint must precede the requested step"
        );
        self.step = saved.step;
        self.state.clone_from(&saved.state);
        ensure!(
            *self == saved,
            "Texture checkpoint does not match the input or seed"
        );
        let bytes = file_io::read_limited(&dir.join("state.bin"), 32 * 192 * 128 * 2, cancel)?;
        ensure!(
            bytes.len() == 32 * 192 * 128 * 2 && file_io::digest(&bytes, cancel)? == self.state,
            "Invalid texture checkpoint"
        );
        let restored = Tensor::f_from_data_size(&bytes, &[1, 32, 192, 128], Kind::BFloat16)?;
        ensure!(
            restored.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Nonfinite texture checkpoint"
        );
        Ok(restored)
    }

    pub(super) fn save(
        &mut self,
        root: &Path,
        step: u16,
        state: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<()> {
        cancel.bail_if_cancelled()?;
        ensure!(
            state.kind() == Kind::BFloat16 && state.size() == [1, 32, 192, 128],
            "Invalid texture state layout"
        );
        let cpu = state.f_to_device(Device::Cpu)?.f_contiguous()?;
        ensure!(
            cpu.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Nonfinite texture trajectory"
        );
        let mut data = vec![0; cpu.numel() * 2];
        cpu.f_copy_data_u8(&mut data, cpu.numel())?;
        self.step = step;
        self.state = file_io::digest(&data, cancel)?;
        let folder = root.join(format!("step-{step:02}"));
        fs::create_dir(&folder)?;
        file_io::write_new(&folder.join("state.bin"), &data, cancel)?;
        file_io::write_new(
            &folder.join("checkpoint.json"),
            facet_json::to_string(self)?.as_bytes(),
            cancel,
        )?;
        Ok(())
    }
}
