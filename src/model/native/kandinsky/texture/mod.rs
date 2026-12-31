//! The three texture phases have independent CUDA leases, output receipts
//! and explicit selector paths. Only one phase's parameters are resident.
mod bank;
mod canvases;
mod checkpoint;
mod conditions;
mod embedding;
mod host_cache;
mod paged;
mod prediction;
mod provenance;
mod rotary;
mod sampler;
mod schedule;
mod streams;
mod texture_report;
mod texture_request;
mod vae;
use super::super::cuda_pass::CudaPass;
use super::super::kandinsky_headroom;
use super::parameters::Parameters;
use super::trace::Trace;
use crate::model::kandinsky::Component;
use crate::model::kandinsky::TexturePhase;
use crate::sdk::Client;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::time::Instant;
use tch::Device;
use tch::Kind;
const LOW: Kind = Kind::BFloat16;
const GPU: Device = Device::Cuda(0);
use teamy_cancellation::CancellationScope;
pub use texture_report::TextureReport;
pub use texture_request::TextureRequest;
use vae::Vae;

/// Evaluate one native texture phase on a guarded CUDA device.
///
/// # Errors
/// Rejects unavailable capacity, incompatible weights, invalid inputs,
/// overwritten destinations and cancelled jobs.
pub fn texture(
    client: &Client,
    request: &TextureRequest<'_>,
    notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<TextureReport> {
    cancel.bail_if_cancelled()?;
    ensure!(
        i32::try_from(request.seed).is_ok(),
        "Texture seed must be 0 through 2147483647"
    );
    let bound = provenance::check(request, cancel)?;
    let mut report = evaluate(client, request, notify, cancel)?;
    report.seed_bound = bound;
    provenance::save(request, &report, cancel)?;
    Ok(report)
}
fn evaluate(
    client: &Client,
    request: &TextureRequest<'_>,
    mut notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<TextureReport> {
    cancel.bail_if_cancelled()?;
    let started = Instant::now();
    let _access = client.model_lease()?;
    let _grad = tch::no_grad_guard();
    tch::set_num_threads(1);
    kandinsky_headroom(14 << 30)?;
    let mut trace = Trace::open(Some(request.output), request.compare, request.trace)?;
    if request.phase == TexturePhase::Sample {
        return sampler::sample(client, request, trace, notify, cancel);
    }
    ensure!(
        request.resume.is_none() && request.until.is_none(),
        "Restart and early stop are sampling-only options"
    );
    let mut host = Parameters::load(
        &client.configuration()?,
        Component::Texture,
        "vae/diffusion_pytorch_model.safetensors",
        cancel,
        &mut notify,
    )?;
    let prefix = match request.phase {
        TexturePhase::Sample => return Err(eyre::eyre!("Internal texture phase mismatch")),
        TexturePhase::Encode => "encoder.",
        TexturePhase::Decode => "decoder.",
    };
    host.tensors.retain(|name, _| name.starts_with(prefix));
    let pass = CudaPass::start_kandinsky(client, Component::Texture, cancel)?;
    // On cancellation the partially uploaded model must drop before the lease.
    let mut weights = host;
    weights.place(&pass, cancel)?;
    let model = Vae {
        weights,
        pass: &pass,
        cancel,
    };
    match request.phase {
        TexturePhase::Sample => return Err(eyre::eyre!("Internal texture phase mismatch")),
        TexturePhase::Encode => model.conditions(request, &mut trace, &mut notify)?,
        TexturePhase::Decode => model.colors(request, &mut trace, &mut notify)?,
    }
    drop(model);
    let gpu = pass.finish(
        format!("Kandinsky3D texture {}", request.phase.name()),
        cancel,
    )?;
    Ok(TextureReport {
        phase: request.phase,
        seed: request.seed,
        seed_bound: false,
        start_step: None,
        completed_steps: None,
        elapsed_ms: u64::try_from(started.elapsed().as_millis())?,
        gpu,
        tensors: trace.rows,
    })
}
