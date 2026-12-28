use super::SampleReport;
use super::Sampling;
use super::Weights;
use super::cuda_pass::CudaPass;
use super::euler::update;
use super::flow_block::FlowBlock;
use super::operator_probe::OperatorProbe;
use super::operator_probe::Recorder;
use crate::model::Role;
use crate::model::Stage;
use crate::sdk::Client;
use crate::sdk::JobCheckpoint;
use crate::sdk::Progress;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::fmt;
use std::fs::File;
use std::sync::Arc;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use tch::no_grad;
use teamy_cancellation::CancellationScope;

const BLOCKS: u64 = 30;
const WIDTH: i64 = 1536;

/// A resident CPU flow network. Only one stage is materialized in memory, while
/// the digest check covers all four. Multiple prepared jobs may reuse the network.
pub struct Flow {
    weights: Weights,
    stage: Stage,
    _lease: Arc<File>,
}
impl fmt::Debug for Flow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Flow")
            .field("stage", &self.stage)
            .field("role", &self.weights.report.role)
            .finish_non_exhaustive()
    }
}

impl Flow {
    /// # Errors
    /// Returns profile contention, checkpoint validation, tensor or cancellation errors.
    pub fn load(
        client: &Client,
        stage: Stage,
        variant: Variant,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        Self::load_resident(
            client,
            Arc::new(client.model_lease()?),
            stage,
            variant,
            observe,
            cancel,
        )
    }

    pub(in crate::model::native) fn load_resident(
        client: &Client,
        lease: Arc<File>,
        stage: Stage,
        variant: Variant,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        Self::load_on(client, lease, stage, variant, observe, None, cancel)
    }

    pub(super) fn load_on(
        client: &Client,
        lease: Arc<File>,
        stage: Stage,
        variant: Variant,
        observe: impl FnMut(&Progress),
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let role = match variant {
            Variant::Turbo => Role::Turbo,
            Variant::Stock => Role::Stock,
        };
        let prefix = match stage {
            Stage::Structure => "model.structure_model.",
            Stage::Shape512 => "model.img2shape_512.",
            Stage::Shape1024 => "model.img2shape.",
            Stage::Texture => "model.shape2txt.",
        };
        let weights = Weights::load_on(
            &client.configuration()?,
            role,
            prefix,
            observe,
            pass,
            cancel,
        )?;
        ensure!(weights.len() == 640, "Unexpected flow parameter count");
        Ok(Self {
            weights,
            stage,
            _lease: lease,
        })
    }

    /// # Errors
    /// Fails if the resident model does not match the requested pass, a tensor
    /// or checkpoint write fails, or cancellation is requested. Completed steps remain.
    pub fn sample(
        &self,
        job: Sampling,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<SampleReport> {
        self.sample_with_receipts(job, observe, |_| Ok(()), cancel)
    }

    pub(super) fn sample_with_receipts(
        &self,
        job: Sampling,
        observe: impl FnMut(&Progress),
        committed: impl FnMut(JobCheckpoint) -> Result<()>,
        cancel: &CancellationScope,
    ) -> Result<SampleReport> {
        self.execute(job, observe, committed, None, None, cancel)
    }

    pub(super) fn move_to_cuda(
        &mut self,
        pass: &mut CudaPass,
        cancel: &CancellationScope,
    ) -> Result<()> {
        self.weights.move_to_cuda(pass, cancel)
    }

    fn progress(&self, job: &Sampling, cuda: bool) -> Result<Progress> {
        ensure!(
            job.checkpoint.cuda == cuda,
            "Flow device and checkpoint mismatch"
        );
        let report = &self.weights.report;
        ensure!(
            self.stage == job.plan.stage
                && report.verified_sha256.as_ref() == Some(&job.checkpoint.weights_sha256),
            "Resident flow does not match this sampling request"
        );
        let after = job.checkpoint.completed;
        let steps = &job.plan.steps[after..job.last];
        let count = steps
            .iter()
            .map(|s| if s.guidance > 1.0 { 2 * BLOCKS } else { BLOCKS })
            .sum();
        Ok(Progress {
            phase: format!("{:?} · sampling", self.stage),
            items_total: Some(count),
            bytes_total: Some(u64::try_from(steps.len() * job.checkpoint.tokens * 32 * 4)?),
            ..Progress::default()
        })
    }

    pub(super) fn execute(
        &self,
        mut job: Sampling,
        mut observe: impl FnMut(&Progress),
        mut committed: impl FnMut(JobCheckpoint) -> Result<()>,
        mut pass: Option<&mut CudaPass>,
        operators: Option<OperatorProbe>,
        cancel: &CancellationScope,
    ) -> Result<SampleReport> {
        cancel.bail_if_cancelled()?;
        let mut progress = self.progress(&job, pass.is_some())?;
        let after = job.checkpoint.completed;
        let steps = &job.plan.steps[after..job.last];
        let start = Instant::now();
        observe(&progress);
        let mut saved = None;
        let negative = steps
            .iter()
            .any(|s| s.guidance > 1.0)
            .then(|| job.image.f_zeros_like())
            .transpose()?;
        for (i, &step) in steps.iter().enumerate() {
            let number = after + i + 1;
            if let Some(gpu) = pass.as_deref_mut() {
                gpu.before(&format!("{:?} step {number}", self.stage), cancel)?;
            }
            let mut evaluate = |branch: &str, context: &Tensor| -> Result<Tensor> {
                no_grad(|| {
                    self.velocity(
                        &job,
                        step.timestep,
                        context,
                        Recorder::image(operators.as_ref(), number).only(branch == "image"),
                        |block| {
                            if let Some(gpu) = pass.as_deref_mut() {
                                gpu.block(cancel)?;
                            }
                            progress.items_done += 1;
                            progress.phase = format!(
                                "{:?} · step {number}/{} · {branch} · block {block}/{BLOCKS}",
                                self.stage,
                                job.plan.steps.len()
                            );
                            progress.measure(start.elapsed());
                            observe(&progress);
                            Ok(())
                        },
                        cancel,
                    )
                })
            };
            let positive = evaluate("image", &job.image)?;
            let uncond = if step.guidance > 1.0 {
                Some(evaluate(
                    "negative",
                    negative
                        .as_ref()
                        .ok_or_else(|| eyre!("Missing negative context"))?,
                )?)
            } else {
                None
            };
            cancel.bail_if_cancelled()?;
            job.state = update(
                &job.state,
                &positive,
                uncond.as_ref(),
                step,
                job.plan.rescale,
            )?
            .f_contiguous()?;
            let mut bytes = vec![0; job.state.numel() * 4];
            job.state.f_copy_data_u8(&mut bytes, job.state.numel())?;
            saved = Some(job.checkpoint.write(&job.output, number, &bytes, cancel)?);
            if let Some(path) = &job.recovery {
                super::recovery::commit(path, &job.checkpoint, &bytes, cancel)?;
                committed(JobCheckpoint {
                    stage: self.stage,
                    completed: number,
                    total: job.plan.steps.len(),
                    restored: false,
                })?;
            }
            progress.bytes_done += u64::try_from(bytes.len())?;
            progress.phase = format!("{:?} · step {number} saved", self.stage);
            progress.measure(start.elapsed());
            observe(&progress);
        }
        let descriptor = saved.ok_or_else(|| eyre!("No flow steps executed"))?;
        Ok(SampleReport {
            complete: job.last == job.plan.steps.len(),
            schedule: job.plan,
            gpu_stage: None,
            operators: operators.map(OperatorProbe::finish).transpose()?,
            weights: self.weights.report.clone(),
            resumed_after: after,
            checkpoint: job.checkpoint,
            latent: descriptor.with_extension("f32"),
            descriptor,
            progress,
        })
    }

    fn velocity(
        &self,
        job: &Sampling,
        time: f32,
        image: &Tensor,
        trace: Recorder<'_>,
        mut block_done: impl FnMut(u64) -> Result<()>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        let w = &self.weights;
        let kind = job.checkpoint.precision.kind();
        let channels = if self.stage == Stage::Structure {
            8
        } else {
            32
        };
        let mut input = job
            .state
            .f_narrow(1, 0, channels)?
            .f_transpose(1, 2)?
            .f_contiguous()?
            .f_to_kind(kind)?;
        if let Some(shape) = &job.shape {
            input = Tensor::f_cat(&[&input, shape], -1)?;
        }
        // The RNG, Euler update and checkpoint remain on the CPU on both backends.
        let input = input.f_to_device(image.device())?;
        let first = trace.first();
        first.record("condition", image)?;
        trace.record("tokens", &input)?;
        let mut x = w.linear(&input, "input_layer", true)?;
        first.record("input", &x)?;
        let t = time_embedding(time, kind)?.f_to_device(image.device())?;
        trace.record("frequency", &t)?;
        let hidden = w.linear(&t, "t_embedder.mlp.0", true)?.f_silu()?;
        let clock = w.linear(&hidden, "t_embedder.mlp.2", true)?;
        first.record("clock", &clock)?;
        let encoded = clock.f_silu()?;
        let modulation = w.linear(&encoded, "adaLN_modulation.1", true)?;
        first.record("modulation", &modulation)?;
        for index in 0..BLOCKS {
            let block = FlowBlock {
                weights: w,
                prefix: format!("blocks.{index}"),
                rotation: &job.rotation,
                trace: first.only(index == 0),
                cancel,
            };
            x = block.forward(&x, &modulation, image)?;
            first.block(index + 1, &x)?;
            block_done(index + 1)?;
        }
        cancel.bail_if_cancelled()?;
        let norm = x.f_layer_norm::<&Tensor>([WIDTH], None, None, 1e-5, false)?;
        first.record("final-norm", &norm)?;
        let predicted = w.linear(&norm, "out_layer", true)?;
        trace.record("velocity", &predicted)?;
        let h = predicted.f_transpose(1, 2)?.f_contiguous()?;
        let out = if channels == 8 {
            h.f_constant_pad_nd([0, 0, 0, 24])?
        } else {
            h
        };
        ensure!(
            out.size3()? == job.state.size3()?,
            "Network returned unexpected velocity dimensions"
        );
        Ok(out.f_to_kind(Kind::Float)?.f_to_device(Device::Cpu)?)
    }
}

fn time_embedding(time: f32, kind: Kind) -> Result<Tensor> {
    let phase = Tensor::f_arange(128, (Kind::Float, Device::Cpu))?
        .f_mul_scalar(-(10_000.0_f64.ln()) / 128.0)?
        .f_exp()?;
    let t = Tensor::f_from_slice(&[time])?
        .f_to_kind(kind)?
        .f_to_kind(Kind::Float)?
        .f_unsqueeze(-1)?;
    let angle = t.f_mul(&phase)?;
    Ok(Tensor::f_cat(&[angle.f_cos()?, angle.f_sin()?], -1)?.f_to_kind(kind)?)
}
