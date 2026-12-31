//! A private control record belongs to one live Mesh process, job and stage.
//! CPU and CUDA processes share the same profile and reservation accounting.
use super::DecodeRequest;
use super::SampleRequest;
use super::cuda_stage::CudaStage;
use crate::model::Precision;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::JobCheckpoint;
use crate::sdk::JobId;
use crate::sdk::Progress;
use crate::sdk::Task;
use crate::sdk::Variant;
use crate::sdk::owner_alive;
use crate::sdk::read_record;
use crate::sdk::replace;
use crate::sdk::try_acquire;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::env;
use std::fs::File;
use std::path::Path;
use std::path::PathBuf;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

pub(super) const PARENT: &str = "TEAMY_MESH_CUDA_JOB";

/// Per-stage sibling files in the command owner's existing private scratch.
pub(super) fn endpoint(root: &Path, stage: impl Into<CudaStage>, kind: &str) -> PathBuf {
    root.join(format!("cuda-{}.{kind}", stage.into().label()))
}

#[derive(Clone)]
pub(super) struct CudaMailbox {
    client: Client,
    root: PathBuf,
    stage: CudaStage,
    id: JobId,
    generation: String,
    pub(super) recovery: PathBuf,
    pub(super) backend: Backend,
    last: Option<Instant>,
}

impl CudaMailbox {
    /// A standalone command must take the profile model lease itself. A
    /// worker pass must match its live parent's exclusive profile, staged
    /// request and current job before it may borrow that parent's ownership.
    pub(super) fn attach(client: &Client, request: &SampleRequest) -> Result<(File, Option<Self>)> {
        match Self::parent()? {
            Some(id) => Self::attach_job(client, request, id),
            None => Ok((client.model_lease()?, None)),
        }
    }
    pub(super) fn parent() -> Result<Option<JobId>> {
        let Some(value) = env::var_os(PARENT) else {
            return Ok(None);
        };
        Ok(Some(
            value
                .to_str()
                .ok_or_else(|| eyre!("Invalid parent job"))?
                .parse()?,
        ))
    }
    pub(super) fn attach_decoder(
        client: &Client,
        request: &DecodeRequest,
    ) -> Result<(File, Option<Self>)> {
        match Self::parent()? {
            Some(id) => Self::attach_decode_job(client, request, id),
            None => Ok((client.model_lease()?, None)),
        }
    }

    fn scratch<'a>(client: &Client, output: &'a Path, stage: CudaStage) -> Result<&'a Path> {
        let root = output
            .parent()
            .ok_or_else(|| eyre!("Missing CUDA scratch"))?;
        ensure!(
            root.parent() == Some(client.home())
                && root
                    .file_name()
                    .and_then(|v| v.to_str())
                    .is_some_and(|name| name.starts_with(stage.scratch()))
                && root.symlink_metadata()?.is_dir()
                && output == root.join(stage.output()),
            "Unexpected native stage directory"
        );
        Ok(root)
    }

    fn attach_decode_job(
        client: &Client,
        request: &DecodeRequest,
        id: JobId,
    ) -> Result<(File, Option<Self>)> {
        let stage = CudaStage::Decode(request.target);
        let root = Self::scratch(client, &request.output, stage)?;
        let saved: DecodeRequest = read_record(&endpoint(root, stage, "request"))?;
        ensure!(saved == *request, "CUDA decoder request changed");
        let (lease, parent) = Self::connect(client, id, root, stage, None)?;
        let precision = if parent.as_ref().is_some_and(|p| p.backend.bf16_vae()) {
            Precision::Bf16
        } else {
            Precision::F32
        };
        ensure!(
            request.precision == precision,
            "CUDA decoder precision changed"
        );
        Ok((lease, parent))
    }

    fn attach_job(
        client: &Client,
        request: &SampleRequest,
        id: JobId,
    ) -> Result<(File, Option<Self>)> {
        let stage = CudaStage::Flow(request.stage);
        let root = Self::scratch(client, &request.output, stage)?;
        let saved: SampleRequest = read_record(&endpoint(root, stage, "request"))?;
        ensure!(
            saved == *request
                && request.resume.is_none()
                && request.until.is_none()
                && request.variant == Variant::Turbo,
            "CUDA request changed"
        );
        let (lease, parent) = Self::connect(client, id, root, stage, Some(request.seed))?;
        let precision = if parent.as_ref().is_some_and(|p| p.backend.bf16_sampler()) {
            Precision::Bf16
        } else {
            Precision::F32
        };
        ensure!(request.precision == precision, "CUDA precision changed");
        Ok((lease, parent))
    }

    pub(super) fn connect(
        client: &Client,
        id: JobId,
        root: &Path,
        stage: CudaStage,
        seed: Option<u32>,
    ) -> Result<(File, Option<Self>)> {
        let spec = client.spec(&id)?;
        ensure!(
            spec.task == Task::GenerateMesh
                && spec.settings.variant == Variant::Turbo
                && seed.is_none_or(|s| spec.settings.seed == s),
            "CUDA inputs do not belong to the parent job"
        );
        let recovery = client.job_dir(
            &spec
                .recovery_id
                .ok_or_else(|| eyre!("Missing native recovery owner"))?,
        )?;
        ensure!(
            recovery.symlink_metadata()?.is_dir(),
            "Invalid CUDA recovery folder"
        );
        let session = Self {
            client: client.clone(),
            root: root.to_owned(),
            stage,
            id,
            generation: spec.generation,
            backend: client.worker_status()?.backend,
            recovery,
            last: None,
        };
        session.confirm()?;
        let lease = try_acquire(&endpoint(root, stage, "lock"))?
            .ok_or_else(|| eyre!("A CUDA child already owns this stage"))?;
        Ok((lease, Some(session)))
    }

    fn path(&self, kind: &str) -> PathBuf {
        endpoint(&self.root, self.stage, kind)
    }

    fn confirm(&self) -> Result<()> {
        let worker = self.client.worker_status()?;
        ensure!(
            worker.running
                && !worker.stopping
                && self.backend == worker.backend
                && self.stage.supported(worker.backend)
                && worker.generation == self.generation
                && worker.active.as_ref() == Some(&self.id)
                && owner_alive(&self.client.home().join("model.lock"))?
                && !self.client.stop_path(&self.generation)?.try_exists()?
                && !self.path("cancel").try_exists()?,
            "CUDA stage lost its parent or received a stop request"
        );
        Ok(())
    }

    /// Limit disk writes during the streaming weight read. Keep the final
    /// event of each stage and observe the parent's cancellation marker.
    pub(super) fn progress(&mut self, progress: &Progress, cancel: &CancellationScope) {
        if self
            .last
            .is_some_and(|t| t.elapsed() < Duration::from_millis(150))
            && progress.items_total != Some(progress.items_done)
        {
            return;
        }
        self.last = Some(Instant::now());
        if let Err(error) = self
            .confirm()
            .and_then(|()| replace(&self.path("progress"), progress))
        {
            tracing::warn!(%error,"CUDA parent channel closed");
            cancel.request_cancel("GPU stage interrupted by the parent");
        }
    }

    /// Keep cancellation live even while a block is building a large CPU
    /// neighbor table or waiting for a CUDA kernel, with no extra device owner.
    pub(super) fn supervise<T>(
        mailbox: Option<Self>,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
        run: impl FnOnce(&mut dyn FnMut(&Progress)) -> Result<T>,
    ) -> Result<T> {
        let Some(mut parent) = mailbox else {
            return run(&mut observe);
        };
        let watcher = parent.clone();
        thread::scope(|scope| {
            let (stop, rx) = sync_channel::<()>(0);
            scope.spawn(move || {
                while let Err(RecvTimeoutError::Timeout) =
                    rx.recv_timeout(Duration::from_millis(180))
                {
                    if cancel.is_cancelled() {
                        break;
                    }
                    if let Err(error) = watcher.confirm() {
                        tracing::warn!(%error,"CUDA parent unavailable");
                        cancel.request_cancel("CUDA stage lost its parent or was cancelled");
                        break;
                    }
                }
            });
            let result = run(&mut |p| parent.progress(p, cancel));
            drop(stop);
            result
        })
    }

    pub(super) fn checkpoint(root: &Path, receipt: &JobCheckpoint) -> Result<()> {
        replace(&endpoint(root, receipt.stage, "checkpoint"), receipt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::DecodeTarget;
    use crate::model::Stage;
    use crate::sdk::JobSpec;
    use crate::sdk::Settings;
    use crate::sdk::WorkerStatus;
    use std::fs;
    use teamy_cancellation::CancellationToken;
    use tempfile::tempdir;

    fn assert_decoder_control(client: &Client, root: &Path, id: &JobId) -> Result<()> {
        let decode = DecodeRequest {
            target: DecodeTarget::Cascade,
            occupancy: root.join("occupancy-32.u8"),
            latent: root.join("flow-Shape512/step-04.f32"),
            guide: None,
            precision: Precision::F32,
            output: root.join("decode-Cascade"),
        };
        let stage = CudaStage::Decode(decode.target);
        let bf16 = DecodeRequest {
            precision: Precision::Bf16,
            ..decode.clone()
        };
        replace(&endpoint(root, stage, "request"), &bf16)?;
        assert!(CudaMailbox::attach_decode_job(client, &bf16, id.clone()).is_err());
        let path = client.home().join("worker.json");
        let original = client.worker_status()?;
        let vae = WorkerStatus {
            backend: Backend::NativeCudaBf16Vae,
            ..original.clone()
        };
        replace(&path, &vae)?;
        let (lease, control) = CudaMailbox::attach_decode_job(client, &bf16, id.clone())?;
        assert_eq!(
            control.expect("BF16 decoder").backend,
            Backend::NativeCudaBf16Vae
        );
        drop(lease);
        replace(&endpoint(root, stage, "request"), &decode)?;
        assert!(CudaMailbox::attach_decode_job(client, &decode, id.clone()).is_err());
        replace(&path, &original)?;
        let (lock, decoder) = CudaMailbox::attach_decode_job(client, &decode, id.clone())?;
        assert!(CudaMailbox::attach_decode_job(client, &decode, id.clone()).is_err());
        assert_ne!(
            CudaStage::Decode(DecodeTarget::Texture).label(),
            CudaStage::Flow(Stage::Texture).label()
        );
        let wrong = DecodeRequest {
            target: DecodeTarget::Surface,
            ..decode.clone()
        };
        assert!(CudaMailbox::attach_decode_job(client, &wrong, id.clone()).is_err());
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            CudaMailbox::supervise(
                decoder,
                |_| {},
                &scope,
                |_| {
                    drop(File::create_new(endpoint(root, stage, "cancel"))?);
                    let start = Instant::now();
                    while !scope.is_cancelled() && start.elapsed() < Duration::from_secs(3) {
                        thread::sleep(Duration::from_millis(30));
                    }
                    assert!(scope.is_cancelled());
                    Ok(())
                },
            )
        })?;
        drop(lock);

        let saved = client.home().join(".decoded-test");
        fs::create_dir(&saved)?;
        for target in [DecodeTarget::Surface, DecodeTarget::Texture] {
            let phase = CudaStage::Decode(target);
            let detail = DecodeRequest {
                target,
                occupancy: root.join("decode-Cascade/occupancy-64.u8"),
                latent: root.join("flow-Shape1024/step-04.f32"),
                guide: (target == DecodeTarget::Texture)
                    .then(|| saved.join("decode-Surface/subdivisions.bin")),
                precision: Precision::F32,
                output: saved.join(phase.output()),
            };
            replace(&endpoint(&saved, phase, "request"), &detail)?;
            let (_lease, control) = CudaMailbox::attach_decode_job(client, &detail, id.clone())?;
            assert!(control.is_some());
            let changed = DecodeRequest {
                latent: root.join("changed.f32"),
                ..detail
            };
            assert!(CudaMailbox::attach_decode_job(client, &changed, id.clone()).is_err());
        }
        Ok(())
    }

    #[test]
    fn child_belongs_to_one_live_job_and_observes_parent_cancellation() -> Result<()> {
        let home = tempdir()?;
        let client = Client::at(home.path())?;
        let root = client.home().join(".native-test");
        fs::create_dir(&root)?;
        let id = JobId::new();
        let dir = client.job_dir(&id)?;
        fs::create_dir_all(&dir)?;
        let worker = WorkerStatus {
            backend: Backend::NativeCuda,
            running: true,
            generation: JobId::new().to_string(),
            active: Some(id.clone()),
            ..WorkerStatus::default()
        };
        let spec = JobSpec {
            task: Task::GenerateMesh,
            settings: Settings::default().for_backend(Backend::NativeCuda),
            input_sha256: String::new(),
            output: None,
            created_utc_ms: 0,
            generation: worker.generation.clone(),
            recovery_id: Some(id.clone()),
            geometry_source: None,
        };
        replace(&dir.join("request.json"), &spec)?;
        replace(&client.home().join("worker.json"), &worker)?;
        let _worker_lock =
            try_acquire(&client.home().join("worker.lock"))?.expect("private test worker");
        let req = SampleRequest {
            stage: Stage::Structure,
            seed: 42,
            variant: Variant::Turbo,
            precision: Precision::F32,
            conditioning: root.join("conditioning-512.f32"),
            occupancy: None,
            shape: None,
            output: root.join("flow-Structure"),
            until: None,
            resume: None,
        };
        replace(&endpoint(&root, req.stage, "request"), &req)?;
        assert!(CudaMailbox::attach_job(&client, &req, id.clone()).is_err());
        let _model = client.model_lease()?;
        let changed = SampleRequest {
            seed: 43,
            ..req.clone()
        };
        assert!(CudaMailbox::attach_job(&client, &changed, id.clone()).is_err());
        assert!(CudaMailbox::attach_job(&client, &req, JobId::new()).is_err());
        // Even a matching request file cannot change a worker's precision.
        let standalone = SampleRequest {
            precision: Precision::Bf16,
            ..req.clone()
        };
        replace(&endpoint(&root, req.stage, "request"), &standalone)?;
        assert!(CudaMailbox::attach_job(&client, &standalone, id.clone()).is_err());
        let path = client.home().join("worker.json");
        replace(
            &path,
            &WorkerStatus {
                backend: Backend::NativeCudaBf16,
                ..worker.clone()
            },
        )?;
        let (lock, bf16) = CudaMailbox::attach_job(&client, &standalone, id.clone())?;
        let bf16 = bf16.expect("active BF16 job");
        assert_eq!(bf16.backend, Backend::NativeCudaBf16);
        replace(&path, &worker)?;
        assert!(bf16.confirm().is_err());
        drop(lock);
        replace(&endpoint(&root, req.stage, "request"), &req)?;
        assert_decoder_control(&client, &root, &id)?;
        let (_lock, parent) = CudaMailbox::attach_job(&client, &req, id.clone())?;
        assert!(CudaMailbox::attach_job(&client, &req, id).is_err());
        let mut parent = parent.expect("private worker mode");
        assert_eq!(parent.recovery, dir);
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let event = Progress {
                items_total: Some(1),
                items_done: 1,
                ..Progress::default()
            };
            parent.progress(&event, &scope);
            assert!(!scope.is_cancelled());
            assert_eq!(read_record::<Progress>(&parent.path("progress"))?, event);
            drop(File::create_new(parent.path("cancel"))?);
            parent.progress(&event, &scope);
            assert!(scope.is_cancelled());
            Ok(())
        })
    }
}
