use super::Backend;
use super::Capabilities;
use super::JobError;
use super::JobId;
use super::JobResult;
use super::JobSnapshot;
use super::JobSpec;
use super::JobState;
use super::Request;
use super::RetryMode;
use super::Task;
use super::WorkerStatus;
use super::acquire;
use super::owner_alive;
use super::read_record;
use super::replace;
use super::retained_job::RetainedJob;
use super::store::read_or_default;
use crate::asset::ExportPart;
use crate::asset::ExportReceipt;
use crate::asset::SourceImage;
use crate::file_io;
use crate::paths::AppHome;
use crate::reference::game_check;
use eyre::Result;
use eyre::WrapErr;
use eyre::ensure;
use std::cmp::Reverse;
use std::fs::File;
use std::fs::{self};
use std::io::ErrorKind;
use std::path::Path;
use std::path::PathBuf;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

/// Typed local client. Refer to the same private profile from each participating process.
#[derive(Clone, Debug)]
pub struct Client {
    pub(crate) home: PathBuf,
}
impl Client {
    /// # Errors
    /// Fails when the per-user profile cannot be resolved.
    pub fn local() -> Result<Self> {
        Self::at(AppHome::resolve()?.0)
    }
    /// # Errors
    /// Relative profile paths are resolved before requesting a separate process.
    pub fn at(root: impl AsRef<Path>) -> Result<Self> {
        let home = absolute(root)?;
        Ok(Self { home })
    }
    #[must_use]
    pub fn home(&self) -> &Path {
        &self.home
    }
    /// The reference and optional native stages share one model slot in a profile.
    /// File locks are released by the OS even after a process failure.
    pub(crate) fn model_lease(&self) -> Result<File> {
        fs::create_dir_all(&self.home)?;
        super::try_acquire(&self.home.join("model.lock"))?
            .ok_or_else(|| eyre::eyre!("A model is already resident in this profile"))
    }

    pub(crate) fn gate(&self, cancel: &CancellationScope) -> Result<File> {
        fs::create_dir_all(&self.home)?;
        acquire(&self.home.join("catalog.lock"), cancel)
    }
    pub(crate) fn job_dir(&self, id: &JobId) -> Result<PathBuf> {
        Ok(self.home.join("jobs").join(id.checked()?))
    }
    pub(crate) fn queue(&self) -> Result<Vec<JobId>> {
        read_or_default(&self.home.join("queue.json"))
    }
    pub(crate) fn set_queue(&self, ids: &[JobId]) -> Result<()> {
        replace(&self.home.join("queue.json"), &ids.to_vec())
    }
    pub(crate) fn save(&self, job: &JobSnapshot) -> Result<()> {
        replace(&self.job_dir(&job.id)?.join("state.json"), job)
    }
    pub(crate) fn spec(&self, id: &JobId) -> Result<JobSpec> {
        read_record(&self.job_dir(id)?.join("request.json"))
    }
    /// # Errors
    /// Reports an unreadable worker state. Never starts a worker.
    pub fn worker_status(&self) -> Result<WorkerStatus> {
        let file = self.home.join("worker.lock");
        let path = self.home.join("worker.json");
        if !owner_alive(&file)? {
            if path.try_exists()? {
                let previous: WorkerStatus = read_record(&path)?;
                if !previous.running && previous.reason.is_some() {
                    return Ok(previous);
                }
            }
            return Ok(WorkerStatus {
                reason: Some("Worker stopped".into()),
                ..WorkerStatus::default()
            });
        }
        if !path.try_exists()? {
            return Ok(WorkerStatus {
                running: true,
                stopping: true,
                reason: Some("Starting worker".into()),
                ..WorkerStatus::default()
            });
        }
        let mut status: WorkerStatus = read_record(&path)?;
        if status.running
            && !status.stopping
            && status.backend.generates()
            && status.reason.is_none()
        {
            status.reason = game_check().err().map(|error| format!("{error:#}"));
        }
        Ok(status)
    }
    /// # Errors
    /// A malformed local worker record is reported as a failure.
    pub fn capabilities(&self) -> Result<Capabilities> {
        Ok(Capabilities::from(&self.worker_status()?))
    }
    /// # Errors
    /// Returns a missing, malformed or stale id error.
    pub fn status(&self, id: &JobId) -> Result<JobSnapshot> {
        let mut job: JobSnapshot = read_record(&self.job_dir(id)?.join("state.json"))
            .wrap_err("Unknown or unreadable Mesh job")?;
        ensure!(
            &job.id == id && job.version == 1 && job.provider == "teamy-mesh",
            "Job identity or version mismatch"
        );
        if let Some(origin) = &job.geometry_source {
            origin.id.checked()?;
            ensure!(
                origin.id != *id
                    && origin.sha256.len() == 64
                    && origin.sha256.bytes().all(|b| b.is_ascii_hexdigit())
                    && job.backend == Some(Backend::NativeKandinsky)
                    && job.settings.kandinsky.textured(),
                "Invalid retained geometry source"
            );
        }
        if let Some(result) = &job.result {
            ensure!(
                result.id == job.id
                    && result.version == job.version
                    && result.provider == job.provider
                    && result.capability == job.capability
                    && result.geometry_source == job.geometry_source,
                "Inconsistent job result identity"
            );
        }
        if !job.state.terminal() {
            let owner = self.worker_status()?;
            if !owner.running || owner.generation != self.spec(id)?.generation {
                job.transition(JobState::Failed,"interrupted",Some(JobError::new("interrupted","The worker exited before recording completion. Inspect the job folder before resubmitting.",false)));
            }
        }
        // Apply the terminal ETA rule to saved v1 records from earlier workers too.
        job.clear_finished_estimates();
        Ok(job)
    }
    /// # Errors
    /// Lists committed jobs and propagates corrupt record failures.
    pub fn list(&self, cancel: &CancellationScope) -> Result<Vec<JobSnapshot>> {
        let dir = self.home.join("jobs");
        if !dir.try_exists()? {
            return Ok(Vec::new());
        }
        let mut items = Vec::new();
        for entry in fs::read_dir(dir)? {
            cancel.bail_if_cancelled()?;
            let entry = entry?;
            if !entry.file_type()?.is_dir() || !entry.path().join("state.json").try_exists()? {
                continue;
            }
            let id = entry.file_name().to_string_lossy().parse::<JobId>()?;
            items.push(self.status(&id)?);
        }
        items.sort_by_key(|j| Reverse(j.created_utc_ms));
        Ok(items)
    }
    /// # Errors
    /// A completed asset is available only after native audit and publication.
    pub fn result(&self, id: &JobId) -> Result<JobResult> {
        let job = self.status(id)?;
        let result = job.result.ok_or_else(|| {
            eyre::eyre!(
                "Job {id} is {} and has no published result",
                job.state.name()
            )
        })?;
        ensure!(
            result.id == *id && result.version == 1 && result.provider == "teamy-mesh",
            "Result identity or version mismatch"
        );
        Ok(result)
    }
    /// # Errors
    /// Export resolves a provider-owned handle locally, ignoring any client-supplied source path.
    pub fn export(
        &self,
        id: &JobId,
        output: &Path,
        part: ExportPart,
        cancel: &CancellationScope,
    ) -> Result<ExportReceipt> {
        let result = self.result(id)?;
        let input = self.retained_path(&result)?;
        ExportReceipt::verified(&input, output, part, Some(&result.sha256), cancel)
    }

    pub(crate) fn retained_path(&self, result: &JobResult) -> Result<PathBuf> {
        let filename = if result.review.is_empty() {
            "model.glb"
        } else {
            "review.glb"
        };
        Ok(self.job_dir(&result.id)?.join(filename))
    }
    /// # Errors
    /// Signals only this job. A running job must acknowledge the stop before reaching cancelled.
    pub fn cancel(&self, id: &JobId, cancel: &CancellationScope) -> Result<JobSnapshot> {
        let _gate = self.gate(cancel)?;
        let mut job = self.status(id)?;
        if job.state.terminal() {
            return Ok(job);
        }
        let queued = job.state == JobState::Queued;
        if queued {
            job.transition(JobState::Cancelled, "cancelled", None);
            self.save(&job)?;
            let mut queue = self.queue()?;
            queue.retain(|item| item != id);
            self.set_queue(&queue)?;
        } else {
            let marker = self.job_dir(id)?.join("cancel");
            if !marker.try_exists()? {
                File::create_new(marker)?;
            }
            job.transition(JobState::Cancelling, "cancelling", None);
            self.save(&job)?;
        }
        Ok(job)
    }

    /// Submit the retained input again as a distinct revision.
    ///
    /// # Errors
    /// Requires an existing terminal job and matching staged input.
    pub fn retry(&self, id: &JobId, cancel: &CancellationScope) -> Result<JobSnapshot> {
        self.retry_with_mode(id, RetryMode::Resume, cancel)
    }

    /// Choose whether to consult saved native work for this new revision.
    ///
    /// # Errors
    /// Requires a terminal job, a matching owner and an unchanged staged source.
    pub fn retry_with_mode(
        &self,
        id: &JobId,
        mode: RetryMode,
        cancel: &CancellationScope,
    ) -> Result<JobSnapshot> {
        cancel.bail_if_cancelled()?;
        let job = self.status(id)?;
        ensure!(job.state.terminal(), "Wait until the existing job finishes");
        self.submit_retained(
            id,
            &RetainedJob {
                spec: self.spec(id)?,
                backend: job.backend,
                mode,
            },
            cancel,
        )
    }

    pub(super) fn submit_retained(
        &self,
        id: &JobId,
        prior: &RetainedJob,
        cancel: &CancellationScope,
    ) -> Result<JobSnapshot> {
        let request = Request {
            capability: prior.spec.task,
            input: self.job_dir(id)?.join("source"),
            output: prior.spec.output.clone(),
            settings: prior.spec.settings,
        };
        self.submit_revision(request, Some(prior), None, cancel)
    }
    fn admission(&self, task: Task) -> Result<WorkerStatus> {
        let owner = self.worker_status()?;
        ensure!(
            owner.running && !owner.stopping && !self.stop_path(&owner.generation)?.try_exists()?,
            "Start a Mesh worker explicitly before submitting work"
        );
        ensure!(
            task == Task::InspectMesh || owner.backend.generates(),
            "This worker supports GLB inspection only"
        );
        ensure!(
            self.queue()?.len() < owner.capacity,
            "Mesh queue full. Wait for an in-flight job to finish"
        );
        Ok(owner)
    }
    /// Stage selected bytes, then atomically admit a job to the worker generation inspected earlier.
    ///
    /// # Errors
    /// Returns a validation, admission, staging, cancellation or persistence error.
    pub fn submit(&self, request: Request, cancel: &CancellationScope) -> Result<JobSnapshot> {
        self.submit_revision(request, None, None, cancel)
    }

    /// Submit exactly the input bytes observed during preview or selection.
    ///
    /// # Errors
    /// Returns a submission error or a digest mismatch before staging a job.
    pub fn submit_verified(
        &self,
        request: Request,
        expected_sha256: &str,
        cancel: &CancellationScope,
    ) -> Result<JobSnapshot> {
        self.submit_revision(request, None, Some(expected_sha256), cancel)
    }

    fn validated_input(
        request: &Request,
        retained: Option<&JobSpec>,
        expected_sha256: Option<&str>,
        cancel: &CancellationScope,
    ) -> Result<(Vec<u8>, String)> {
        let limit = match request.capability {
            Task::GenerateMesh => 256 * 1024 * 1024,
            Task::InspectMesh => 512 * 1024 * 1024,
        };
        let bytes = file_io::read_limited(&request.input, limit, cancel)?;
        let (bytes, hash) = match request.capability {
            Task::GenerateMesh => {
                let source = SourceImage::decode(bytes, cancel)?;
                (source.bytes, source.digest)
            }
            Task::InspectMesh => {
                ensure!(bytes.starts_with(b"glTF"), "Expected a GLB file");
                let digest = file_io::digest(&bytes, cancel)?;
                (bytes, digest)
            }
        };
        // Check the exact bytes that will be staged. A separate pre-read
        // permits a changed source between validation and the second open.
        if let Some(expected) = expected_sha256 {
            ensure!(
                hash.eq_ignore_ascii_case(expected),
                "Input SHA-256 mismatch. Check the selected file and prepare it again."
            );
        }
        if let Some(original) = retained {
            ensure!(hash == original.input_sha256, "The retained input changed");
        }
        Ok((bytes, hash))
    }

    fn submit_revision(
        &self,
        request: Request,
        prior: Option<&RetainedJob>,
        expected_sha256: Option<&str>,
        cancel: &CancellationScope,
    ) -> Result<JobSnapshot> {
        request.settings.validate()?;
        let mode = prior.map_or(RetryMode::Fresh, |r| r.mode);
        let previous = prior.map(|r| &r.spec);
        let recovery_id = previous.and_then(|s| s.recovery_id.clone());
        let owner = self.admission(request.capability)?;
        if request.capability == Task::GenerateMesh {
            request.settings.validate_for(owner.backend)?;
            if let Some(prior) = prior {
                prior.check_backend(owner.backend)?;
            }
            game_check()?;
            self.configuration()?
                .validate_generation(request.settings)?;
        }
        let (bytes, hash) = Self::validated_input(&request, previous, expected_sha256, cancel)?;
        let output = request.output.map(absolute).transpose()?;
        if let Some(root) = &output {
            ensure!(
                !root.try_exists()? || root.is_dir(),
                "Output must be a folder"
            );
        }
        let id = JobId::new();
        let dir = self.job_dir(&id)?;
        fs::create_dir_all(self.home.join("jobs"))?;
        fs::create_dir(&dir)?;
        let admitted = (|| -> Result<JobSnapshot> {
            let spec = JobSpec {
                task: request.capability,
                settings: request.settings,
                output,
                input_sha256: hash,
                created_utc_ms: chrono::Utc::now().timestamp_millis(),
                generation: owner.generation,
                recovery_id: (owner.backend.native() && request.capability == Task::GenerateMesh)
                    .then(|| mode.chain(recovery_id, &id)),
                // A selected shape is part of the input, never a sampler checkpoint.
                geometry_source: previous.and_then(|s| s.geometry_source.clone()),
            };
            file_io::write_new(&dir.join("source"), &bytes, cancel)?;
            replace(&dir.join("request.json"), &spec)?;
            let _gate = self.gate(cancel)?;
            let current = self.admission(spec.task)?;
            ensure!(
                current.generation == spec.generation,
                "Worker changed before submission. No job admitted"
            );
            let mut queue = self.queue()?;
            if let Some(prior) = prior {
                prior.check_queue(self, &queue, cancel)?;
            }
            let mut job = JobSnapshot::new(id.clone(), &spec, u64::try_from(bytes.len())?);
            job.backend = Some(owner.backend);
            self.save(&job)?;
            queue.push(id);
            self.set_queue(&queue)?;
            Ok(job)
        })();
        if admitted.is_err() {
            // This directory was created exclusively above. Remove only this attempt's
            // known files. Never traverse any path supplied as an export destination.
            for file in ["state.json", "request.json", "source"] {
                if let Err(error) = fs::remove_file(dir.join(file))
                    && error.kind() != ErrorKind::NotFound
                {
                    tracing::warn!(%error,"Incomplete submission cleanup failed");
                }
            }
            if let Err(error) = fs::remove_dir(&dir) {
                tracing::warn!(%error,"Staging directory still present");
            }
        }
        admitted
    }
}

#[cfg(test)]
mod tests {
    use super::Client;
    use eyre::Result;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn fresh_profile_allows_only_one_model_and_freezes_configuration() -> Result<()> {
        let root = tempfile::tempdir()?;
        let client = Client::at(root.path().join("fresh"))?;
        let second = Client::at(client.home())?;
        let lease = client.model_lease()?;
        let issue = second.model_lease().expect_err("second resident model");
        assert!(issue.to_string().contains("already resident"));
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let err = second
                .configure(None, &scope)
                .expect_err("resident configuration must stay stable");
            assert!(err.to_string().contains("already resident"));
            drop(lease);
            second.configure(None, &scope)?;
            let _reacquired = second.model_lease()?;
            Ok(())
        })
    }
}
