use super::SampleReport;
use super::Sampling;
use super::Weights;
use super::cuda_pass::CudaPass;
use super::euler::update;
use super::euler::update_tensor;
use super::flow_attention::FlowAttention;
use super::flow_block::FlowBlock;
use super::operator_probe::OperatorProbe;
use super::operator_probe::Recorder;
use super::page_plan::PagePlan;
use super::session_scope;
use super::session_weights;
use crate::model::EulerStep;
use crate::model::Role;
use crate::model::Stage;
use crate::model::StructureEvaluation;
use crate::sdk::Client;
use crate::sdk::FlowTransfer;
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
    session_read: Option<u64>,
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
        let config = client.configuration()?;
        let (weights, session_read) = if let Some(gpu) = pass
            && session_scope::active(stage.into())?
        {
            ensure!(
                role == Role::Turbo,
                "CUDA session requires the Turbo checkpoint"
            );
            let (weights, read) = session_weights::load(&config, stage, observe, gpu, cancel)?;
            (weights, Some(read))
        } else {
            (
                Weights::load_on(
                    &config,
                    role,
                    session_weights::prefix(stage),
                    observe,
                    pass,
                    cancel,
                )?,
                None,
            )
        };
        ensure!(weights.len() == 640, "Unexpected flow parameter count");
        Ok(Self {
            weights,
            session_read,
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
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Option<FlowTransfer>> {
        let bytes = self
            .weights
            .upload(pass, self.session_read == Some(0), observe, cancel)?;
        let Some(file_read_bytes) = self.session_read else {
            return Ok(None);
        };
        let transfer = FlowTransfer {
            file_read_bytes,
            uploaded_bytes: bytes,
            uploaded_tensors: u32::try_from(self.weights.len())?,
            retained_host_bytes: session_weights::retained(),
        };
        ensure!(
            transfer.valid(&format!("{:?}", self.stage)),
            "Incomplete session parameter accounting"
        );
        Ok(Some(transfer))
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
        let pages = PagePlan::for_checkpoint(&job.checkpoint)?;
        let attention = FlowAttention::select(pages.kernel, cancel)?;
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
            let evaluate = |branch: &str, context: &Tensor| -> Result<Tensor> {
                no_grad(|| {
                    self.velocity(
                        &job,
                        step.timestep,
                        context,
                        (
                            Recorder::image(operators.as_ref(), number).only(branch != "negative"),
                            &attention,
                        ),
                        |block| {
                            if let Some(gpu) = pass.as_deref_mut() {
                                gpu.block(cancel)?;
                            }
                            progress.items_done += if branch == "paired" { 2 } else { 1 };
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
            let (positive, uncond) = evaluate_branches(
                &job.image,
                negative.as_ref(),
                step.guidance > 1.0,
                job.checkpoint
                    .evaluation
                    .is_some_and(StructureEvaluation::pairs_branches),
                evaluate,
            )?;
            cancel.bail_if_cancelled()?;
            let (next, bytes) = next_latent(&job, &positive, uncond.as_ref(), step)?;
            job.state = next;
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
        #[cfg(mesh_cuda_warp)]
        attention.close()?;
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
        (trace, attention): (Recorder<'_>, &FlowAttention),
        block_done: impl FnMut(u64) -> Result<()>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        if job
            .checkpoint
            .evaluation
            .is_some_and(StructureEvaluation::streamed)
        {
            #[cfg(mesh_cuda_warp)]
            if let FlowAttention::Warp(kernel) = attention {
                return super::stream::velocity(
                    &self.weights,
                    job,
                    time,
                    image,
                    (kernel, trace),
                    block_done,
                    cancel,
                );
            }
            eyre::bail!("Streamed evaluation requires the verified warp kernel");
        }
        self.in_core_velocity(job, time, image, (trace, attention), block_done, cancel)
    }

    fn in_core_velocity(
        &self,
        job: &Sampling,
        time: f32,
        image: &Tensor,
        (trace, attention): (Recorder<'_>, &FlowAttention),
        mut block_done: impl FnMut(u64) -> Result<()>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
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
        // The RNG and checkpoint stay on the CPU in all modes. The tensor
        // Euler comparison additionally keeps velocity on the accelerator.
        let batch = image.size3()?.0;
        let input = input.f_to_device(image.device())?;
        let input = if batch == 2 {
            ensure!(
                job.checkpoint
                    .evaluation
                    .is_some_and(StructureEvaluation::pairs_branches),
                "A paired branch needs the explicit evaluation control"
            );
            input.f_repeat([2, 1, 1])?
        } else {
            ensure!(batch == 1, "Unexpected context batch");
            input
        };
        let first = trace.first();
        first.record("condition", image)?;
        trace.record("tokens", &input)?;
        let mut x = w.linear(&input, "input_layer", true)?;
        first.record("input", &x)?;
        let clock_device = if job.checkpoint.evaluation.is_some() {
            image.device()
        } else {
            Device::Cpu
        };
        let t = time_embedding(time, kind, batch, clock_device)?.f_to_device(image.device())?;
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
                attention,
                full_mlp: job.checkpoint.evaluation.is_some_and(|mode| {
                    mode == StructureEvaluation::WarpMlp || mode.tensor_euler()
                }),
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
            out.size3()? == (batch, 32, job.state.size3()?.2),
            "Network returned unexpected velocity dimensions"
        );
        let out = out.f_to_kind(Kind::Float)?;
        if job
            .checkpoint
            .evaluation
            .is_some_and(StructureEvaluation::tensor_euler)
        {
            Ok(out)
        } else {
            Ok(out.f_to_device(Device::Cpu)?)
        }
    }
}

fn next_latent(
    job: &Sampling,
    positive: &Tensor,
    negative: Option<&Tensor>,
    step: EulerStep,
) -> Result<(Tensor, Vec<u8>)> {
    let advance = if job
        .checkpoint
        .evaluation
        .is_some_and(StructureEvaluation::tensor_euler)
    {
        update_tensor
    } else {
        update
    };
    #[cfg(mesh_cuda_warp)]
    let advance = if job
        .checkpoint
        .evaluation
        .is_some_and(StructureEvaluation::streamed)
    {
        super::stream::advance
    } else {
        advance
    };
    let state = advance(&job.state, positive, negative, step, job.plan.rescale)?.f_contiguous()?;
    let mut bytes = vec![0; state.numel() * 4];
    state.f_copy_data_u8(&mut bytes, state.numel())?;
    Ok((state, bytes))
}

fn evaluate_branches(
    image: &Tensor,
    negative: Option<&Tensor>,
    guided: bool,
    paired: bool,
    mut evaluate: impl FnMut(&str, &Tensor) -> Result<Tensor>,
) -> Result<(Tensor, Option<Tensor>)> {
    if !guided {
        return Ok((evaluate("image", image)?, None));
    }
    let negative = negative.ok_or_else(|| eyre!("Missing negative context"))?;
    if paired {
        let contexts = Tensor::f_cat(&[negative, image], 0)?;
        let output = evaluate("paired", &contexts)?;
        ensure!(output.size3()?.0 == 2, "Expected a negative and image pair");
        Ok((output.f_narrow(0, 1, 1)?, Some(output.f_narrow(0, 0, 1)?)))
    } else {
        Ok((
            evaluate("image", image)?,
            Some(evaluate("negative", negative)?),
        ))
    }
}

pub(super) fn time_embedding(time: f32, kind: Kind, batch: i64, device: Device) -> Result<Tensor> {
    let phase = Tensor::f_arange(128, (Kind::Float, device))?
        .f_mul_scalar(-(10_000.0_f64.ln()) / 128.0)?
        .f_exp()?;
    let t = Tensor::f_from_slice(&[time])?
        .f_repeat([batch])?
        .f_to_device(device)?
        .f_to_kind(kind)?
        .f_to_kind(Kind::Float)?
        .f_unsqueeze(-1)?;
    let angle = t.f_mul(&phase)?;
    Ok(Tensor::f_cat(&[angle.f_cos()?, angle.f_sin()?], -1)?.f_to_kind(kind)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_negative_first_and_return_image_first_only_on_guided_steps() -> Result<()> {
        let image = Tensor::f_from_slice(&[0.75_f32])?.f_view([1, 1, 1])?;
        let zeros = image.f_zeros_like()?;
        for (guided, paired, calls) in [
            (true, true, 1),
            (true, false, 2),
            (false, true, 1),
            (false, false, 1),
        ] {
            let mut observed = Vec::new();
            let (predicted, negative) =
                evaluate_branches(&image, Some(&zeros), guided, paired, |name, context| {
                    observed.push(name.to_owned());
                    if name == "paired" {
                        assert_eq!(context.size3()?, (2, 1, 1));
                        assert!(context.f_narrow(0, 0, 1)?.f_equal(&zeros)?);
                    }
                    Ok(context.shallow_clone())
                })?;
            assert_eq!(observed.len(), calls);
            assert!(predicted.f_equal(&image)?);
            assert_eq!(negative.is_some(), guided);
            if let Some(uncond) = negative {
                assert!(uncond.f_equal(&zeros)?);
            }
        }
        Ok(())
    }

    #[test]
    fn paired_clocks_match_the_single_branch_embedding() -> Result<()> {
        for kind in [Kind::Float, Kind::BFloat16] {
            let single = time_embedding(1000.0, kind, 1, Device::Cpu)?;
            let both = time_embedding(1000.0, kind, 2, Device::Cpu)?;
            assert_eq!(both.size2()?, (2, 256));
            assert!(single.f_repeat([2, 1])?.f_equal(&both)?);
        }
        Ok(())
    }
}
