use super::native_job::NativeJob;
use super::pipeline::Pipeline;
use super::require_cpu;
use crate::model::Stage;
use crate::reference::game_check;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::JobSpec;
use crate::sdk::NativeStage;
use crate::sdk::Variant;
use crate::worker::Artifact;
use crate::worker::Reporter;
use eyre::Result;
use eyre::WrapErr;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;
use teamy_cancellation::CancellationScope;
use tempfile::Builder;

/// Temporary arrays are local to one job. Each explicit retry chain also keeps
/// its most recent completed flow steps in its original private job folder.
pub(crate) struct NativeRuntime {
    client: Client,
    resident: Option<Pipeline>,
    backend: Backend,
}

impl NativeRuntime {
    pub(crate) fn discover(
        client: &Client,
        backend: Backend,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        require_cpu()?;
        let config = client.configuration()?;
        if backend.cuda() {
            config.validate(Variant::Turbo)?;
            super::cuda_child::validate_runtime()?;
            eyre::ensure!(
                !backend.bf16_sampler() || cfg!(mesh_cuda_warp),
                "The BF16 worker requires the optional sm_89 kernel. Build with TEAMY_MESH_BUILD_WARP=1"
            );
        }
        if let Err(turbo) = config.validate(Variant::Turbo) {
            config
                .validate(Variant::Stock)
                .wrap_err_with(|| format!("Turbo also unavailable ({turbo:#})"))?;
        }
        tch::set_num_threads(1);
        Ok(Self {
            client: client.clone(),
            resident: None,
            backend,
        })
    }
    pub(crate) fn loaded(&self) -> Option<Variant> {
        self.resident.as_ref().map(|model| model.variant)
    }

    pub(crate) fn release(&mut self) {
        self.resident = None;
    }

    pub(crate) fn generate(
        &mut self,
        spec: &JobSpec,
        source: Vec<u8>,
        reporter: &Reporter,
        cancel: &CancellationScope,
    ) -> Result<Artifact> {
        cancel.bail_if_cancelled()?;
        require_cpu()?;
        game_check()?;
        let started = Instant::now();
        let variant = spec.settings.variant;
        if self.loaded() != Some(variant) {
            self.release();
        }
        let scratch = Builder::new()
            .prefix(".native-")
            .tempdir_in(self.client.home())?;
        let recovery = spec
            .recovery_id
            .as_ref()
            .map(|id| self.client.job_dir(id))
            .transpose()?;
        if let Some(directory) = &recovery {
            eyre::ensure!(
                directory.symlink_metadata()?.is_dir(),
                "Missing private recovery folder"
            );
        }
        let mut job = NativeJob {
            session: (self.backend == Backend::NativeCudaSession).then(|| RefCell::new(None)),
            recovery: recovery.as_deref(),
            root: scratch.path(),
            input_sha256: &spec.input_sha256,
            settings: spec.settings,
            reporter,
            cancel,
            seconds: BTreeMap::new(),
        };
        let warm = self
            .resident
            .as_ref()
            .is_some_and(|p| p.fully_loaded() || p.can_reuse(&job));
        #[cfg(windows)]
        if !warm && self.resident.is_some() && memory_check(false).is_err() {
            self.release();
        }
        #[cfg(windows)]
        memory_check(warm)?;
        if self.resident.is_none() {
            self.resident = Some(Pipeline::new(&self.client, variant, self.backend)?);
        }
        let pipeline = self
            .resident
            .as_mut()
            .ok_or_else(|| eyre::eyre!("No CPU pipeline"))?;
        let export_only = pipeline.can_reuse(&job);
        // Skip expensive encoding for a fresh job when there is no GPU
        // capacity. Retries and cached revisions may require no device at
        // all. Every actual pass rechecks under the common lease.
        if self.backend.cuda() && !export_only {
            let checkpoint = recovery
                .as_deref()
                .map(|dir| super::recovery::path_for(dir, Stage::Structure).try_exists())
                .transpose()?
                .unwrap_or(false);
            if !checkpoint {
                reporter.stage("Checking GPU before image encoding")?;
                self.client
                    .native_admission(NativeStage::Pipeline, cancel)?
                    .require("native CUDA generation")?;
            }
        }
        let (bytes, assembly) = match pipeline.generate(&mut job, source) {
            Ok(bytes) => bytes,
            Err(error) => {
                if !pipeline.keep_resident(&job, export_only) {
                    self.release();
                } else if export_only && !pipeline.can_reuse(&job) {
                    return Err(error).wrap_err(
                        "Cached mesh failed validation and was discarded. Retry to regenerate it",
                    );
                }
                return Err(error);
            }
        };
        let stage_seconds = job.seconds;
        if let Err(error) = scratch.close() {
            tracing::warn!(%error,"Unable to clear this job's temporary native arrays");
        }
        Ok(Artifact {
            bytes,
            stage_seconds,
            gpu_stages: reporter.gpu_stages()?,
            worker_ms: Some(u64::try_from(started.elapsed().as_millis())?),
            warm: Some(warm),
            reused_decode: Some(export_only),
            reused_index: Some(assembly.reused_index),
            reused_surface: Some(assembly.reused_surface),
            postprocess: Some(assembly.postprocess),
            export_timing: Some(assembly.export_timing),
        })
    }
}

#[cfg(windows)]
pub(super) fn available_memory() -> Result<u64> {
    use windows::Win32::System::SystemInformation::GlobalMemoryStatusEx;
    use windows::Win32::System::SystemInformation::MEMORYSTATUSEX;
    let mut status = MEMORYSTATUSEX {
        dwLength: u32::try_from(size_of::<MEMORYSTATUSEX>())?,
        ..MEMORYSTATUSEX::default()
    };
    // SAFETY: The correctly sized, initialized structure is writable throughout this call.
    unsafe { GlobalMemoryStatusEx(&raw mut status) }?;
    // Windows can run out of process commit before it runs out of RAM.
    // This is uncommitted capacity, not the configured page file size.
    Ok(status.ullAvailPhys.min(status.ullAvailPageFile))
}

#[cfg(not(windows))]
pub(super) fn available_memory() -> Result<u64> {
    eyre::bail!("CUDA host memory accounting requires Windows")
}

/// Respect the smaller of available physical memory and remaining commit.
/// Keep allowance for the desktop throughout offloaded generation.
pub(crate) fn kandinsky_headroom(extra: u64) -> Result<()> {
    use crate::model::kandinsky::CapacityError;
    use eyre::ensure;
    let available = available_memory()?;
    let required = extra.saturating_add(6 << 30);
    ensure!(
        available >= required,
        CapacityError::Host {
            required_mib: required.div_ceil(1 << 20),
            available_mib: available >> 20
        }
    );
    Ok(())
}

#[cfg(windows)]
fn memory_check(warm: bool) -> Result<()> {
    use eyre::ensure;
    let free = available_memory()?;
    // A cold model holds about 13 GiB of verified parameters. Keep additional host
    // memory available for transient sparse features, attention and the desktop.
    let gib = if warm { 8_u64 } else { 21_u64 };
    ensure!(
        free >= gib * (1 << 30),
        "Native generation needs {gib} GiB free RAM and Windows commit. Limiting free bytes {}",
        free
    );
    Ok(())
}
