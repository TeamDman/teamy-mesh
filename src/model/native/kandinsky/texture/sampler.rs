use super::super::super::cuda_pass::CudaPass;
use super::super::super::kandinsky_headroom;
use super::super::TensorInfo;
use super::super::trace::Trace;
use super::GPU;
use super::LOW;
use super::TextureReport;
use super::TextureRequest;
use super::bank::Bank;
use super::checkpoint::Checkpoint;
use super::prediction::Prediction;
use super::rotary::Rotary;
use super::schedule::Schedule;
use crate::model::kandinsky::Component;
use crate::sdk::Client;
use crate::sdk::EtaBasis;
use crate::sdk::KandinskyCheckpoint;
use crate::sdk::Progress;
use crate::sdk::TextureTransfer;
use crate::sdk::Trajectory;
use eyre::Result;
use eyre::ensure;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

fn sampling_progress(start: u16, until: u16, bytes: u64) -> Progress {
    Progress {
        phase: format!("Kandinsky3D texture steps {} to {until}", start + 1),
        items_total: Some(u64::from(until - start)),
        bytes_total: Some(bytes),
        kandinsky_checkpoint: (start != 0).then_some(KandinskyCheckpoint {
            stage: Trajectory::Texture,
            completed: start,
            total: 20,
            restored: true,
        }),
        eta_basis: EtaBasis::Items,
        ..Progress::default()
    }
}

pub(super) fn sample(
    client: &Client,
    request: &TextureRequest<'_>,
    mut trace: Trace<'_>,
    mut notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<TextureReport> {
    let duration = Instant::now();
    let until = request.until.unwrap_or(20);
    ensure!(
        (1..=20).contains(&until),
        "Choose 1 through 20 texture updates"
    );
    let (model, input) = TensorInfo::read(
        request.input,
        "model_input",
        &[1, 64, 192, 128],
        64 * 192 * 128,
        cancel,
    )?;
    let (image, condition) = TensorInfo::read(
        request.input,
        "image_condition",
        &[1, 64, 64, 64],
        64 * 64 * 64,
        cancel,
    )?;
    let mut checkpoint = Checkpoint::new(request, model, image);
    let latent = if let Some(path) = request.resume {
        checkpoint.read(path, until, cancel)?
    } else {
        input.f_narrow(1, 0, 32)?.f_to_kind(LOW)?
    };
    let start = checkpoint.step;
    kandinsky_headroom(16 << 30)?;
    let pass = CudaPass::start_kandinsky(client, Component::Texture, cancel)?;
    // CUDA tensors drop before CudaPass empties the allocator on all exits.
    let bytes = u64::from(until - start) * TextureTransfer::STEP_BYTES;
    let bank = Bank::load(
        &client.configuration()?,
        until - start,
        &pass,
        &mut notify,
        cancel,
    )?;
    {
        let schedule = Schedule::new(&mut trace, cancel)?;
        let model = Prediction {
            bank: &bank,
            pass: &pass,
            rope: Rotary::new(&mut trace, cancel)?,
            condition: condition.f_to_kind(LOW)?.f_to_device(GPU)?,
            control: input
                .f_narrow(1, 32, 32)?
                .f_to_kind(LOW)?
                .f_to_device(GPU)?,
            cancel,
        };
        let mut state = latent.f_to_device(GPU)?;
        let mut progress = sampling_progress(start, until, bytes);
        notify(&progress);
        let started = Instant::now();
        for step in start..until {
            pass.before("Kandinsky3D texture diffusion", cancel)?;
            let i = i64::from(step);
            let time = schedule.timesteps.f_narrow(0, i, 1)?;
            let audit = (step == 0 && trace.tracing()).then_some(&mut trace);
            let output = model.guided(&state, &time, audit)?;
            state = schedule.step(i, &state, &output)?;
            pass.block(cancel)?;
            let done = step + 1;
            trace.record(&format!("maps_step{done}"), &state, done == until, cancel)?;
            if done < 20 && (done.is_multiple_of(5) || done == until) {
                checkpoint.save(request.output, done, &state, cancel)?;
                progress.kandinsky_checkpoint = Some(KandinskyCheckpoint {
                    stage: Trajectory::Texture,
                    completed: done,
                    total: 20,
                    restored: false,
                });
            }
            progress.items_done = u64::from(done - start);
            progress.bytes_done = bank.traffic()?.uploaded_bytes;
            progress.measure(started.elapsed());
            notify(&progress);
        }
    }
    let traffic = bank.traffic()?;
    drop(bank);
    let mut gpu = pass.finish("Kandinsky3D texture diffusion".into(), cancel)?;
    gpu.texture_transfer = Some(traffic);
    ensure!(
        gpu.valid() && traffic.uploaded_bytes == bytes,
        "Invalid texture transfer receipt"
    );
    Ok(TextureReport {
        phase: request.phase,
        seed: request.seed,
        seed_bound: false,
        start_step: Some(start),
        completed_steps: Some(until),
        elapsed_ms: u64::try_from(duration.elapsed().as_millis())?,
        gpu,
        tensors: trace.rows,
    })
}
