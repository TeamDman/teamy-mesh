use super::FlowRequest;
use super::TensorInfo;
use crate::file_io;
use crate::model::kandinsky::Flow;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::Path;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// Versioned restart data for one CPU-authenticated, GPU-evaluated FP16 flow.
#[derive(Debug, Clone, Facet, PartialEq, Eq)]
pub struct FlowCheckpoint {
    pub format: u16,
    pub stage: Flow,
    pub seed: u32,
    pub features_sha256: String,
    pub positions_sha256: String,
    pub anchors_sha256: Option<String>,
    pub completed_steps: u16,
    pub state_sha256: String,
}
impl FlowCheckpoint {
    pub(super) fn initial(
        request: &FlowRequest<'_>,
        features: &TensorInfo,
        positions: &TensorInfo,
        anchors: Option<&TensorInfo>,
    ) -> Self {
        Self {
            format: 1,
            stage: request.stage,
            seed: request.seed,
            features_sha256: features.sha256.clone(),
            positions_sha256: positions.sha256.clone(),
            anchors_sha256: anchors.map(|a| a.sha256.clone()),
            completed_steps: 0,
            state_sha256: String::new(),
        }
    }
    pub(super) fn restore(
        &mut self,
        folder: &Path,
        until: u16,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let raw = file_io::read_limited(&folder.join("checkpoint.json"), 4096, cancel)?;
        let previous: Self = facet_json::from_slice(&raw)?;
        ensure!(
            previous.completed_steps > 0 && previous.completed_steps < until,
            "Checkpoint must precede the requested step"
        );
        self.completed_steps = previous.completed_steps;
        self.state_sha256.clone_from(&previous.state_sha256);
        ensure!(
            previous == *self,
            "Incompatible stage, seed or image conditions"
        );
        let [tokens, width] = self.stage.latent_shape();
        let len = tokens * width * 4;
        let bytes = file_io::read_limited(&folder.join("state.bin"), len, cancel)?;
        ensure!(
            bytes.len() == len && file_io::digest(&bytes, cancel)? == self.state_sha256,
            "Damaged geometry checkpoint"
        );
        let state = Tensor::f_from_data_size(
            &bytes,
            &[1, i64::try_from(tokens)?, i64::try_from(width)?],
            Kind::Float,
        )?;
        ensure!(
            state.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Nonfinite checkpoint"
        );
        Ok(state)
    }
    pub(super) fn save(
        &mut self,
        folder: &Path,
        current: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<()> {
        cancel.bail_if_cancelled()?;
        let state = current.f_to_device(Device::Cpu)?.f_contiguous()?;
        let [tokens, width] = self.stage.latent_shape();
        ensure!(
            state.kind() == Kind::Float
                && state.size3()? == (1, i64::try_from(tokens)?, i64::try_from(width)?)
                && state.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Invalid latent state"
        );
        let mut bytes = vec![0u8; state.numel() * 4];
        state.f_copy_data_u8(&mut bytes, state.numel())?;
        self.state_sha256 = file_io::digest(&bytes, cancel)?;
        let step = folder.join(format!("step-{:02}", self.completed_steps));
        file_io::write_new(&step.join("state.bin"), &bytes, cancel)?;
        file_io::write_new(
            &step.join("checkpoint.json"),
            facet_json::to_string(self)?.as_bytes(),
            cancel,
        )?;
        Ok(())
    }
}
