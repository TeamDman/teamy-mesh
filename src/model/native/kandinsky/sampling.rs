use super::super::cuda_pass::CudaPass;
use super::FlowCheckpoint;
use super::FlowReport;
use super::FlowRequest;
use super::di_t::DiT;
use super::flow_inputs::FlowInputs;
use super::parameters::Parameters;
use super::trace::Trace;
use crate::model::kandinsky::Component;
use crate::model::kandinsky::Flow;
use crate::sdk::Client;
use crate::sdk::EtaBasis;
use crate::sdk::KandinskyCheckpoint;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::sync::Mutex;
use std::time::Instant;
use tch::Cuda;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) static DRAW: Mutex<()> = Mutex::new(());
fn draw(stage: Flow, seed: u32) -> Result<Tensor> {
    let _rng = DRAW
        .lock()
        .map_err(|e| eyre::eyre!("Geometry random stream interrupted: {e}"))?;
    // Both reference stages intentionally start independent streams at the same seed.
    Cuda::manual_seed(u64::from(seed));
    let [tokens, width] = stage.latent_shape();
    Ok(Tensor::f_randn(
        [1, i64::try_from(tokens)?, i64::try_from(width)?],
        (Kind::Float, Device::Cuda(0)),
    )?)
}
fn advance(
    state: &Tensor,
    change: f32,
    prediction: &Tensor,
    negative: Option<&Tensor>,
) -> Result<Tensor> {
    let velocity = if let Some(unconditional) = negative {
        let positive = prediction.f_to_kind(Kind::Float)?;
        let delta = positive.f_sub(&unconditional.f_to_kind(Kind::Float)?)?;
        positive.f_add(&delta.f_mul_scalar(3.)?)?
    } else {
        prediction.shallow_clone()
    };
    let delta = if negative.is_some() {
        f64::from(change)
    } else {
        f64::from(half::f16::from_f32(change).to_f32())
    };
    Ok(state.f_sub(&velocity.f_mul_scalar(delta)?)?)
}

fn run(
    pass: &CudaPass,
    request: &FlowRequest<'_>,
    mut inputs: FlowInputs,
    weights: Parameters,
    trace: &mut Trace<'_>,
    notify: &mut impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<FlowCheckpoint> {
    let stage = request.stage;
    let name = stage.name();
    let net = DiT::prepare(&inputs, weights, pass, cancel)?;
    let mut latent = if let Some(restart) = inputs.restart.take() {
        restart.f_to_device(Device::Cuda(0))?
    } else {
        let draw = draw(stage, request.seed)?;
        trace.record(&format!("{name}_noise"), &draw, false, cancel)?;
        draw
    };
    trace.record(
        &format!("{name}_coordinates"),
        &inputs.coordinates,
        false,
        cancel,
    )?;
    let mut checkpoint = inputs.checkpoint;
    let start = Instant::now();
    let first = checkpoint.completed_steps;
    let mut progress = Progress {
        phase: format!("Kandinsky3D {name} steps {} to {}", first + 1, inputs.until),
        items_total: Some(u64::from(inputs.until - first)),
        kandinsky_checkpoint: (first != 0).then_some(KandinskyCheckpoint {
            stage: stage.into(),
            completed: first,
            total: stage.steps(),
            restored: true,
        }),
        eta_basis: EtaBasis::Items,
        ..Progress::default()
    };
    notify(&progress);
    let sigmas = stage.sigmas();
    pass.before("Kandinsky3D flow prediction", cancel)?;
    for i in first..inputs.until {
        let sigma = sigmas[usize::from(i)];
        let delta = sigma - sigmas[usize::from(i) + 1];
        let diagnostics = (i == 0 && trace.tracing()).then_some(&mut *trace);
        let prediction = net.predict(&latent, sigma, true, diagnostics, cancel)?;
        let negative = if sigma >= 0.5 {
            Some(net.predict(&latent, sigma, false, None, cancel)?)
        } else {
            None
        };
        if i == 0 {
            trace.record(&format!("{name}_positive"), &prediction, false, cancel)?;
            if let Some(neg) = &negative {
                trace.record(&format!("{name}_negative"), neg, false, cancel)?;
            }
        }
        latent = advance(&latent, delta, &prediction, negative.as_ref())?;
        pass.block(cancel)?;
        checkpoint.completed_steps = i + 1;
        let step = i + 1;
        if [1, 2, stage.steps() / 2, stage.steps()].contains(&step) {
            trace.record(&format!("{name}_step{step}"), &latent, false, cancel)?;
        }
        if step == inputs.until || step.is_multiple_of(5) {
            checkpoint.save(request.output, &latent, cancel)?;
            if step < stage.steps() {
                progress.kandinsky_checkpoint = Some(KandinskyCheckpoint {
                    stage: stage.into(),
                    completed: step,
                    total: stage.steps(),
                    restored: false,
                });
            }
        }
        progress.items_done = u64::from(step - first);
        progress.measure(start.elapsed());
        notify(&progress);
    }
    if inputs.until == stage.steps() {
        trace.record(
            &format!("{name}_latents"),
            &net.denormalize(&latent)?,
            true,
            cancel,
        )?;
    }
    net.close()?;
    Ok(checkpoint)
}

/// Evaluate one pinned FP16 geometry transformer. Each milestone is
/// atomically published after its raw data and can resume in a new folder.
/// # Errors
/// Rejects missing or incompatible conditions, a busy model, insufficient
/// GPU capacity or unsupported attention. Cancellation preserves prior steps.
pub fn sample(
    client: &Client,
    request: &FlowRequest<'_>,
    mut notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<FlowReport> {
    cancel.bail_if_cancelled()?;
    let start = Instant::now();
    let _lease = client.model_lease()?;
    let _grad = tch::no_grad_guard();
    tch::set_num_threads(1);
    let inputs = FlowInputs::open(request, cancel)?;
    ensure!(
        request.compare.is_none() || request.seed == 42,
        "Comparison traces require the original seed 42"
    );
    let mut trace = Trace::open(Some(request.output), request.compare, request.trace)?;
    let file = match request.stage {
        Flow::Coarse => "coarse_transformer/diffusion_pytorch_model.safetensors",
        Flow::Detail => "transformer/diffusion_pytorch_model.safetensors",
    };
    let pass = CudaPass::start_kandinsky(client, Component::Geometry, cancel)?;
    let weights = Parameters::geometry(&client.configuration()?, file, cancel, &mut notify, &pass)?;
    let checkpoint = run(
        &pass,
        request,
        inputs,
        weights,
        &mut trace,
        &mut notify,
        cancel,
    )?;
    let gpu = pass.finish(format!("Kandinsky3D {} flow", request.stage.name()), cancel)?;
    Ok(FlowReport {
        completed: checkpoint.completed_steps == request.stage.steps(),
        checkpoint,
        elapsed_ms: u64::try_from(start.elapsed().as_millis())?,
        gpu,
        tensors: trace.rows,
    })
}
