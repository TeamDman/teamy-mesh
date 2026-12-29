//! Only a supervised child sees the device. A session may reuse its context
//! within a single job, after releasing all tensors from the previous stage.
use super::DecodeRequest;
use super::SampleCheckpoint;
use super::SampleReport;
use super::SampleRequest;
use super::Sampling;
use super::cuda_mailbox::PARENT;
use super::cuda_mailbox::endpoint;
use super::cuda_stage::CudaStage;
use super::device_session::DeviceSession;
use super::native_job::NativeJob;
use crate::file_io;
use crate::model::DecodeReport;
use crate::model::DecodeTarget;
use crate::model::DecoderBatch;
use crate::model::Precision;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::GpuStageMemory;
use crate::sdk::JobCheckpoint;
use crate::sdk::NativeStage;
use crate::sdk::Progress;
use crate::sdk::read_record;
use crate::sdk::replace;
use eyre::Result;
use eyre::WrapErr;
use eyre::bail;
use eyre::ensure;
use eyre::eyre;
use std::env;
use std::fs;
use std::fs::File;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::process::Child;
use std::process::Command;
use std::process::ExitStatus;
use std::process::Stdio;
use std::thread;
use std::time::Duration;
use std::time::Instant;
#[cfg(windows)]
use windows::Win32::System::Threading::CREATE_NO_WINDOW;

pub(super) fn validate_runtime() -> Result<()> {
    ensure!(
        cfg!(mesh_cuda_sdk),
        "Build the native worker with local CUDA_PATH headers and LibTorch 2.11.0+cu128 to enforce its allocator ceiling"
    );
    let home = PathBuf::from(env::var_os("LIBTORCH").ok_or_else(|| eyre!("Missing LIBTORCH"))?);
    ensure!(
        home.is_absolute()
            && home.join("lib/torch_cuda.dll").is_file()
            && fs::read_to_string(home.join("build-version"))?.trim() == "2.11.0+cu128",
        "Native CUDA requires the pinned 2.11.0+cu128 runtime"
    );
    for key in [
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_NO_CUDA_MEMORY_CACHING",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    ] {
        ensure!(
            env::var_os(key).is_none(),
            "Conflicting CUDA override {key}"
        );
    }
    Ok(())
}

pub(super) fn command(client: &Client, root: &Path, stage: CudaStage) -> Result<Command> {
    let parent = client.worker_status()?;
    ensure!(
        parent.running
            && !parent.stopping
            && stage.supported(parent.backend)
            && parent.pid == process::id(),
        "Not the generation owner"
    );
    let id = parent.active.ok_or_else(|| eyre!("Missing CUDA job"))?;
    let path = |kind| endpoint(root, stage, kind);
    let mut cmd = Command::new(env::current_exe()?);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW.0);
    cmd.env(PARENT, id.to_string())
        .env("TEAMY_MESH_HOME", client.home())
        .env_remove("TEAMY_MESH_WINDOW")
        .env("CUDA_VISIBLE_DEVICES", "0")
        .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        .env("NVIDIA_TF32_OVERRIDE", "0")
        .env("PYTORCH_ALLOC_CONF", "per_process_memory_fraction:0.5")
        .stdin(Stdio::null());
    if parent.backend != Backend::NativeCudaSession {
        cmd.stdout(File::create_new(path("json"))?)
            .stderr(File::create_new(path("log"))?);
    }
    Ok(cmd)
}

pub(super) fn forward(job: &NativeJob<'_>, root: &Path, stage: CudaStage) -> Result<()> {
    let file = endpoint(root, stage, "progress");
    if file.try_exists()? {
        let step: Progress = read_record(&file)?;
        job.reporter.native(&step, job.cancel);
    }
    let file = endpoint(root, stage, "checkpoint");
    if file.try_exists()? {
        let saved: JobCheckpoint = read_record(&file)?;
        ensure!(
            CudaStage::Flow(saved.stage) == stage
                && saved.completed > 0
                && saved.completed <= saved.total,
            "Invalid CUDA step receipt"
        );
        job.reporter.checkpoint(saved)?;
    }
    Ok(())
}

fn wait(
    child: &mut Child,
    job: &NativeJob<'_>,
    root: &Path,
    stage: CudaStage,
) -> Result<ExitStatus> {
    loop {
        let status = child.try_wait()?;
        forward(job, root, stage)?;
        if let Some(status) = status {
            return Ok(status);
        }
        job.cancel.bail_if_cancelled()?;
        thread::sleep(Duration::from_millis(115));
    }
}

pub(super) fn retire(
    child: &mut Child,
    job: &NativeJob<'_>,
    root: &Path,
    stage: CudaStage,
) -> Result<()> {
    let signal = endpoint(root, stage, "cancel");
    if let Err(error) = File::create_new(signal) {
        tracing::warn!(%error,"CUDA cancellation signal failed");
    }
    let then = Instant::now();
    while child.try_wait()?.is_none() {
        if then.elapsed() > Duration::from_secs(20) {
            // Use only this owned, still-live child handle, never a PID lookup.
            child.kill()?;
            let _ = child.wait()?;
            bail!(
                "The private CUDA child did not acknowledge cancellation within 20 s and had to be terminated"
            );
        }
        thread::sleep(Duration::from_millis(90));
    }
    forward(job, root, stage)
}

fn verify(
    req: &SampleRequest,
    prepared: &Sampling,
    report: &SampleReport,
    job: &NativeJob<'_>,
) -> Result<PathBuf> {
    ensure!(
        report.complete
            && report.schedule == prepared.plan
            && report.resumed_after == prepared.checkpoint.completed
            && report.checkpoint.completed == prepared.last
            && report.descriptor == SampleCheckpoint::destination(&req.output, prepared.last)
            && report.latent == report.descriptor.with_extension("f32")
            && report.weights.verified_sha256.as_ref() == Some(&prepared.checkpoint.weights_sha256),
        "CUDA child returned inconsistent settings or paths"
    );
    let descriptor: SampleCheckpoint = read_record(&report.descriptor)?;
    ensure!(descriptor == report.checkpoint, "CUDA descriptor changed");
    let (step, _) = prepared.checkpoint.read(&report.descriptor, job.cancel)?;
    ensure!(step == prepared.last, "Missing final CUDA step");
    Ok(report.latent.clone())
}

pub(super) fn sample(
    client: &Client,
    job: &NativeJob<'_>,
    request: &SampleRequest,
    prepared: &Sampling,
) -> Result<(PathBuf, GpuStageMemory)> {
    job.cancel.bail_if_cancelled()?;
    let stage = request.stage;
    let task = CudaStage::Flow(stage);
    let root = job.root;
    replace(&endpoint(root, task, "request"), request)?;
    let mut cmd = command(client, root, task)?;
    cmd.args([
        "--output-format",
        "json",
        "model",
        "sample",
        "--cuda",
        "--variant",
        "turbo",
        "--precision",
        match request.precision {
            Precision::F32 => "f32",
            Precision::Bf16 => "bf16",
        },
        "--stage",
    ])
    .arg(format!("{stage:?}").to_lowercase())
    .arg("--seed")
    .arg(request.seed.to_string())
    .arg("--conditioning")
    .arg(&request.conditioning)
    .arg("--output")
    .arg(&request.output);
    if let Some(mask) = &request.occupancy {
        cmd.arg("--occupancy").arg(mask);
    }
    if let Some(shape) = &request.shape {
        cmd.arg("--shape").arg(shape);
    }

    let bytes = launch(client, job, root, task, cmd)?;
    let report: SampleReport = facet_json::from_slice(&bytes)?;
    let path = verify(request, prepared, &report, job)?;
    Ok((path, memory(job, task, report.gpu_stage)?))
}

pub(super) fn memory(
    job: &NativeJob<'_>,
    stage: CudaStage,
    data: Option<GpuStageMemory>,
) -> Result<GpuStageMemory> {
    let mut data = data.ok_or_else(|| eyre!("Missing CUDA allocator report"))?;
    ensure!(
        data.session_pid.is_none(),
        "Unexpected process claim in CUDA allocation report"
    );
    if let Some(session) = &job.session {
        data.session_pid = Some(
            session
                .try_borrow()?
                .as_ref()
                .ok_or_else(|| eyre!("Missing CUDA process handle"))?
                .pid(),
        );
    }
    ensure!(
        data.valid()
            && data.flow_transfer.is_some()
                == (job.session.is_some() && matches!(stage, CudaStage::Flow(_)))
            && data
                .board
                .as_ref()
                .is_some_and(|b| b.samples >= 6 && b.total_mib == 24_564)
            && data.stage == stage.label()
            && data.peak_reserved_bytes > 0
            && data.allocator_ceiling_mib == Some(NativeStage::from(stage).ceiling_mib())
            && data.incremental_reserved_bytes == data.peak_reserved_bytes,
        "Inconsistent CUDA memory record"
    );
    Ok(data)
}

pub(super) fn decode(
    client: &Client,
    job: &NativeJob<'_>,
    request: &DecodeRequest,
) -> Result<(PathBuf, GpuStageMemory)> {
    job.cancel.bail_if_cancelled()?;
    let stage = CudaStage::Decode(request.target);
    let backend = client.worker_status()?.backend;
    let paged = backend.bf16_sampler();
    let batch = DecoderBatch::worker(backend, request.target);
    let root = request
        .output
        .parent()
        .ok_or_else(|| eyre!("Missing decoder output root"))?;
    replace(&endpoint(root, stage, "request"), request)?;
    let mut cmd = command(client, root, stage)?;
    cmd.args([
        "--output-format",
        "json",
        "model",
        "decode",
        "--cuda",
        "--target",
    ])
    .arg(format!("{:?}", request.target).to_lowercase())
    .args([
        "--precision",
        match request.precision {
            Precision::Bf16 => "bf16",
            Precision::F32 => "f32",
        },
        "--occupancy",
    ])
    .arg(&request.occupancy)
    .arg("--latent")
    .arg(&request.latent)
    .arg("--output")
    .arg(&request.output);
    if paged {
        cmd.args(["--stream", "--cache-neighbors"]);
    }
    if let Some(guide) = &request.guide {
        cmd.arg("--guide").arg(guide);
    }
    let bytes = launch(client, job, root, stage, cmd)?;
    let report: DecodeReport = facet_json::from_slice(&bytes)?;
    let receipt: DecodeReport = read_record(&request.output.join("decode.json"))?;
    let hash = |path: &Path| {
        file_io::digest(
            &file_io::read_limited(path, 4 * 1024 * 1024, job.cancel)?,
            job.cancel,
        )
    };
    ensure!(
        report == receipt
            && report.output == request.output
            && report.target == request.target
            && report.precision == request.precision
            && report.host_page_rows
                == paged.then_some(batch.map_or(2048, DecoderBatch::row_limit))
            && report.layers.is_none()
            && report.batch == batch
            && report.cached_source_bytes.is_some() == paged
            && report
                .cached_source_bytes
                .is_none_or(|size| size <= request.target.source_limit())
            && report.weights.verified_sha256.as_ref() == Some(&report.weights.expected_sha256)
            && report.latent_sha256 == hash(&request.latent)?
            && report.occupancy_sha256 == hash(&request.occupancy)?,
        "CUDA decoder receipt or inputs changed"
    );
    if let Some(guide) = &request.guide {
        ensure!(
            report.guide_sha256.as_ref() == Some(&hash(guide)?),
            "Subdivisions changed during CUDA decoding"
        );
    }
    if request.target == DecodeTarget::Cascade {
        let grid = report.checked_file(
            &request.output,
            "occupancy-64.u8",
            64_usize.pow(3),
            job.cancel,
        )?;
        ensure!(
            grid.iter().all(|&b| b <= 1)
                && grid.iter().filter(|&&b| b != 0).count() == report.output_cells,
            "Invalid CUDA cascade occupancy"
        );
    }
    Ok((report.output, memory(job, stage, report.gpu_stage)?))
}

pub(super) fn launch(
    client: &Client,
    job: &NativeJob<'_>,
    root: &Path,
    stage: CudaStage,
    mut cmd: Command,
) -> Result<Vec<u8>> {
    job.cancel.bail_if_cancelled()?;
    let label = stage.label();
    job.reporter.stage(&format!("{label} · checking GPU"))?;
    if let Some(slot) = &job.session {
        let mut slot = slot.try_borrow_mut()?;
        if slot.is_none() {
            ensure!(
                stage == CudaStage::Dino,
                "CUDA sessions begin with image conditioning"
            );
            client
                .native_admission(stage.into(), job.cancel)?
                .require("native CUDA session")?;
            *slot = Some(DeviceSession::start(client, job)?);
        }
        // The child holds the common mutex across stages and performs
        // subsequent advisory and cold checks on that same thread.
        return slot
            .as_mut()
            .ok_or_else(|| eyre!("Missing CUDA session"))?
            .execute(job, root, stage);
    }
    client
        .native_admission(stage.into(), job.cancel)?
        .require("native CUDA pass")?;
    let mut child = cmd.spawn().wrap_err("Starting guarded CUDA child")?;
    let status = match wait(&mut child, job, root, stage) {
        Ok(status) => status,
        Err(error) => {
            retire(&mut child, job, root, stage)
                .wrap_err("Waiting for the CUDA child to retire")?;
            return Err(error);
        }
    };
    job.cancel.bail_if_cancelled()?;
    if !status.success() {
        let details = diagnostic(&endpoint(root, stage, "log"));
        bail!("CUDA {label} failed ({status}). {details}");
    }
    let receipt = endpoint(root, stage, "json");
    file_io::read_limited(&receipt, 4 * 1024 * 1024, job.cancel)
}

pub(super) fn diagnostic(path: &Path) -> String {
    use std::io;
    use std::io::Read;
    use std::io::Seek;
    use std::io::SeekFrom;
    let read = || -> io::Result<String> {
        let mut f = File::open(path)?;
        let count = i64::try_from(f.metadata()?.len().min(2048)).unwrap_or(2048);
        f.seek(SeekFrom::End(-count))?;
        let mut buf = Vec::new();
        f.take(2048).read_to_end(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).trim().to_owned())
    };
    read().unwrap_or_else(|e| format!("Diagnostic unavailable ({e})"))
}
