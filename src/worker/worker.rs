use super::Artifact;
use super::Reporter;
use super::engine::Engine;
use crate::asset::Asset;
use crate::asset::Inspection;
use crate::file_io;
use crate::reference::game_check;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::JobError;
use crate::sdk::JobId;
use crate::sdk::JobResult;
use crate::sdk::JobSnapshot;
use crate::sdk::JobSpec;
use crate::sdk::JobState;
use crate::sdk::Task;
use crate::sdk::WorkerStatus;
use crate::sdk::replace;
use crate::sdk::take_lease;
#[cfg(test)]
use crate::sdk::try_acquire;
use eyre::Result;
use eyre::WrapErr;
use eyre::ensure;
use eyre::eyre;
use std::collections::BTreeMap;
use std::convert::identity;
use std::env;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::mpsc::{self};
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;
use uuid::Uuid;

/// Serve a private local job queue until explicit stop or cancellation. The shared GPU mutex
/// and the only reference model remain on this same thread throughout their lifetime.
///
/// # Errors
/// A conflicting worker, unavailable runtime or broken durable store stops the service.
pub fn serve(
    client: &Client,
    backend: Backend,
    capacity: usize,
    idle_seconds: u64,
    cancel: &CancellationScope,
) -> Result<()> {
    ensure!(capacity > 0, "Queue capacity must be positive");
    let generation =
        env::var("TEAMY_MESH_GENERATION").unwrap_or_else(|_| Uuid::new_v4().simple().to_string());
    let stop = client.stop_path(&generation)?;
    let mut state = WorkerStatus {
        running: true,
        generation,
        pid: process::id(),
        backend,
        capacity,
        idle_seconds,
        stopping: true,
        reason: Some("Preparing worker".into()),
        ..WorkerStatus::default()
    };
    let status = client.home.join("worker.json");
    let _owner = {
        let _gate = client.gate(cancel)?;
        let owner = take_lease(&client.home.join("worker.lock"), cancel)?
            .ok_or_else(|| eyre!("A Mesh worker already owns the profile"))?;
        replace(&status, &state)?;
        // Old jobs belong to a departed generation. They remain inspectable, never replayed.
        client.set_queue(&[])?;
        owner
    };
    let mut runtime = None;
    let outcome = (|| -> Result<()> {
        runtime = Engine::discover(client, backend, cancel)?;
        state.reason = None;
        publish_worker(client, &mut state, &stop, cancel)?;
        tracing::info!(
            operation = "serve",
            phase = "ready",
            backend = backend.name(),
            capacity,
            "Mesh worker ready"
        );
        let mut idle = Instant::now();
        while !cancel.is_cancelled() && !stop.try_exists()? {
            if let Some(runtime) = runtime.as_mut() {
                runtime.idle(idle.elapsed(), idle_seconds, cancel)?;
            }
            let loaded = runtime.as_ref().and_then(Engine::loaded);
            if loaded != state.loaded {
                state.loaded = loaded;
                publish_worker(client, &mut state, &stop, cancel)?;
            }
            let queue = client.queue()?;
            let Some(id) = queue.first() else {
                thread::sleep(Duration::from_millis(150));
                continue;
            };
            let Some(mut job) = claim(client, id, cancel)? else {
                continue;
            };
            state.active = Some(id.clone());
            publish_worker(client, &mut state, &stop, cancel)?;
            if state.stopping {
                break;
            }
            process(client, &mut job, &stop, runtime.as_mut(), cancel)?;
            finish_job(client, &mut state, &stop, id, runtime.as_ref(), cancel)?;
            if state.stopping {
                break;
            }
            idle = Instant::now();
        }
        Ok(())
    })();
    if let Err(error) = &outcome {
        state.reason = Some(format!("Worker failed: {error:#}"));
    }
    let cleanup = shutdown(client, &mut state, &status, &stop, runtime.as_mut());
    if let Err(error) = cleanup {
        return if let Err(failure) = outcome {
            Err(failure).wrap_err_with(|| format!("Shutdown also failed: {error:#}"))
        } else {
            Err(error)
        };
    }
    outcome
}

fn finish_job(
    client: &Client,
    state: &mut WorkerStatus,
    stop: &Path,
    id: &JobId,
    runtime: Option<&Engine>,
    parent: &CancellationScope,
) -> Result<()> {
    // A user interrupt ends computation, but must not prevent committing the final record.
    CancellationToken::new().with_scope(|cleanup| -> Result<()> {
        let _gate = client.gate(&cleanup)?;
        let mut queue = client.queue()?;
        queue.retain(|entry| entry != id);
        client.set_queue(&queue)?;
        state.active = None;
        state.loaded = runtime.and_then(Engine::loaded);
        let issue = runtime.and_then(Engine::unconfirmed);
        state.stopping = stop.try_exists()? || parent.is_cancelled() || issue.is_some();
        if let Some(reason) = issue {
            state.reason = Some(format!("Reference stop not confirmed: {reason}"));
        }
        replace(&client.home.join("worker.json"), state)
    })
}

fn shutdown(
    client: &Client,
    state: &mut WorkerStatus,
    status: &Path,
    stop: &Path,
    runtime: Option<&mut Engine>,
) -> Result<()> {
    CancellationToken::new().with_scope(|cleanup| -> Result<()> {
        let mut issues = Vec::new();
        {
            let _gate = client.gate(&cleanup)?;
            state.stopping = true;
            if let Err(error) = replace(status, state) {
                issues.push(format!("Closing admission: {error:#}"));
            }
        }
        if let Some(engine) = runtime
            && let Err(error) = engine.shutdown()
        {
            issues.push(format!("Engine shutdown not confirmed: {error:#}"));
        }
        let _gate = client.gate(&cleanup)?;
        match client.queue() {
            Ok(ids) => {
                for id in ids {
                    if let Err(error) = cancel_on_shutdown(client, &id) {
                        issues.push(format!("Closing job {id}: {error:#}"));
                    }
                }
            }
            Err(error) => issues.push(format!("Reading queue: {error:#}")),
        }
        if let Err(error) = client.set_queue(&[]) {
            issues.push(format!("Draining queue: {error:#}"));
        }
        if stop.try_exists()?
            && let Err(error) = fs::remove_file(stop)
        {
            issues.push(format!("Removing stop marker: {error:#}"));
        }
        state.running = false;
        state.active = None;
        state.loaded = None;
        if !issues.is_empty() {
            let cause = state
                .reason
                .take()
                .map_or_else(String::new, |message| format!("{message} | "));
            state.reason = Some(format!("{cause}{}", issues.join(" | ")));
        }
        replace(status, state)?;
        ensure!(
            issues.is_empty(),
            "Worker shutdown incomplete: {}",
            issues.join(" | ")
        );
        Ok(())
    })
}

fn cancel_on_shutdown(client: &Client, id: &JobId) -> Result<()> {
    let mut job = client.status(id)?;
    if !job.state.terminal() {
        job.transition(JobState::Cancelled, "worker stopped", None);
        client.save(&job)?;
    }
    Ok(())
}

fn publish_worker(
    client: &Client,
    state: &mut WorkerStatus,
    stop: &Path,
    cancel: &CancellationScope,
) -> Result<()> {
    CancellationToken::new().with_scope(|cleanup| -> Result<()> {
        let _gate = client.gate(&cleanup)?;
        state.stopping = stop.try_exists()? || cancel.is_cancelled();
        replace(&client.home.join("worker.json"), state)
    })
}

fn claim(client: &Client, id: &JobId, cancel: &CancellationScope) -> Result<Option<JobSnapshot>> {
    let _gate = client.gate(cancel)?;
    let mut job = client.status(id)?;
    if job.state != JobState::Queued {
        let mut queue = client.queue()?;
        queue.retain(|x| x != id);
        client.set_queue(&queue)?;
        return Ok(None);
    }
    job.transition(JobState::Running, "checking input", None);
    client.save(&job)?;
    Ok(Some(job))
}

fn monitor_job(
    client: &Client,
    mut current: JobSnapshot,
    stop: &Path,
    marker: &Path,
    monitor_scope: &CancellationScope,
    updates: &Reporter,
    rx: &mpsc::Receiver<()>,
) -> Result<()> {
    let mut last = Instant::now();
    loop {
        match rx.recv_timeout(Duration::from_millis(125)) {
            Ok(()) | Err(RecvTimeoutError::Disconnected) => return Ok(()),
            Err(RecvTimeoutError::Timeout) => {}
        }
        if current.capability == Task::GenerateMesh
            && current.backend.is_some_and(Backend::native)
            && let Err(issue) = game_check()
        {
            tracing::warn!(%issue, "Releasing native generation");
            monitor_scope.request_cancel("Native generation guard changed during inference");
            return Ok(());
        }
        if stop.try_exists()? || marker.try_exists()? || monitor_scope.is_cancelled() {
            monitor_scope.request_cancel("Requested stop for this Mesh job");
            return Ok(());
        }
        let p = updates.snapshot(false)?;
        if p.job.phase != current.stage
            || p.last_checkpoint != current.last_checkpoint
            || p.job.kandinsky_checkpoint != current.progress.kandinsky_checkpoint
            || p.volume != current.volume
            || last.elapsed() >= Duration::from_millis(750)
        {
            let _gate = client.gate(monitor_scope)?;
            if marker.try_exists()? {
                monitor_scope.request_cancel("Mesh job cancelled");
                return Ok(());
            }
            current.update(p.job);
            current.stage_progress = p.step;
            current.gpu_stages = p.gpu_stages;
            current.last_checkpoint = p.last_checkpoint;
            current.volume = p.volume;
            client.save(&current)?;
            last = Instant::now();
        }
    }
}

fn process(
    client: &Client,
    job: &mut JobSnapshot,
    stop: &Path,
    mut runtime: Option<&mut Engine>,
    parent: &CancellationScope,
) -> Result<()> {
    let dir = client.job_dir(&job.id)?;
    let reporter = Reporter::new(job.progress.clone(), &dir);
    let marker = dir.join("cancel");
    let mut cancelled = false;
    // A regular nested scope shares its signal. Forward parent intent one way so
    // cancelling a single item cannot stop this worker or sibling submissions.
    let signal = teamy_cancellation::CancellationToken::new();
    let child = signal.clone();
    let _link = parent.register_listener(move |reason| child.request_cancel(reason));
    let result = signal.with_scope(|scope| -> Result<(JobResult, Option<JobError>)> {
        if stop.try_exists()? || marker.try_exists()? || parent.is_cancelled() {
            scope.request_cancel("Mesh job cancelled before dispatch");
            scope.bail_if_cancelled()?;
        }
        let (tx, rx) = mpsc::sync_channel::<()>(1);
        let base = job.clone();
        let monitor_scope = scope.clone();
        let updates = reporter.clone();
        let result = thread::scope(|threads| -> Result<(JobResult, Option<JobError>)> {
            let marker = &marker;
            let monitor = threads.spawn(move || {
                let result = monitor_job(client, base, stop, marker, &monitor_scope, &updates, &rx);
                if result.is_err() {
                    monitor_scope.request_cancel("Lost contact with the local job queue");
                }
                result
            });
            let outcome = perform(client, job, runtime.as_deref_mut(), &reporter, &scope);
            drop(tx);
            let monitor_result = monitor
                .join()
                .map_err(|panic| eyre!("Progress monitor panicked: {panic:?}"))
                .and_then(identity);
            if let Err(error) = monitor_result {
                tracing::warn!(%error,"Job progress monitor ended early");
            }
            outcome
        });
        cancelled = scope.is_cancelled();
        result
    });
    if (cancelled || marker.try_exists()? || parent.is_cancelled() || stop.try_exists()?)
        && job.capability == Task::GenerateMesh
        && job.backend.is_some_and(Backend::native)
        && let Some(engine) = runtime.as_deref_mut()
    {
        engine.shutdown()?;
    }
    let done = result.is_ok();
    let latest = reporter.snapshot(done)?;
    job.update(latest.job);
    job.stage_progress = latest.step;
    job.gpu_stages = latest.gpu_stages;
    job.last_checkpoint = latest.last_checkpoint;
    job.volume = latest.volume;
    match result {
        Ok((value, issue)) => {
            job.gpu_stages.clone_from(&value.gpu_stages);
            job.result = Some(value);
            if issue.is_some() {
                job.transition(JobState::Partial, "local result retained", issue);
            } else {
                job.transition(JobState::Succeeded, "complete", None);
            }
        }
        Err(error) => {
            if let Some(error) = runtime.and_then(|r| r.unconfirmed()) {
                job.transition(
                    JobState::Failed,
                    "unconfirmed shutdown",
                    Some(JobError::new("shutdown", error, false)),
                );
            } else if cancelled
                || parent.is_cancelled()
                || marker.try_exists()?
                || stop.try_exists()?
            {
                job.transition(JobState::Cancelled, "cancelled", None);
            } else {
                let failure = JobError::worker(&error);
                tracing::error!(operation="mesh",job=%job.id,phase=%job.stage,message=%failure.message,"Mesh job failed");
                job.transition(JobState::Failed, "failed", Some(failure));
            }
        }
    }
    CancellationToken::new().with_scope(|cleanup| -> Result<()> {
        let _gate = client.gate(&cleanup)?;
        client.save(job)
    })
}

fn inspect_artifact(
    task: Task,
    artifact: &Artifact,
    reporter: &Reporter,
    cancel: &CancellationScope,
) -> Result<Inspection> {
    reporter.stage("inspecting topology")?;
    let asset = Asset::decode(&artifact.bytes, cancel)?;
    match task {
        Task::GenerateMesh => asset.inspect_overlaps(|p| reporter.native(p, cancel), cancel),
        Task::InspectMesh => asset.inspect(cancel),
    }
}

fn perform(
    client: &Client,
    job: &JobSnapshot,
    runtime: Option<&mut Engine>,
    reporter: &Reporter,
    cancel: &CancellationScope,
) -> Result<(JobResult, Option<JobError>)> {
    let spec = client.spec(&job.id)?;
    spec.settings.validate()?;
    let dir = &reporter.directory;
    let limit = match spec.task {
        Task::GenerateMesh => 256 * 1024 * 1024,
        Task::InspectMesh => 512 * 1024 * 1024,
    };
    let source = file_io::read_observed(
        &dir.join("source"),
        limit,
        |bytes| reporter.received(bytes),
        cancel,
    )?;
    ensure!(
        file_io::digest(&source, cancel)? == spec.input_sha256,
        "Staged source changed before dispatch"
    );
    ensure!(
        spec.settings == job.settings
            && spec.task == job.capability
            && spec.geometry_source == job.geometry_source
            && (spec.geometry_source.is_none()
                || (job.backend == Some(Backend::NativeKandinsky)
                    && spec.task == Task::GenerateMesh
                    && spec.settings.kandinsky.textured())),
        "Submission changed before dispatch"
    );
    if spec.task == Task::GenerateMesh {
        spec.settings.validate_for(
            job.backend
                .ok_or_else(|| eyre!("Missing generation backend"))?,
        )?;
    }
    let artifact = match spec.task {
        Task::GenerateMesh => runtime
            .ok_or_else(|| eyre!("No generation worker selected"))?
            .generate(&spec, source, reporter, cancel)?,
        Task::InspectMesh => Artifact {
            bytes: source,
            stage_seconds: BTreeMap::new(),
            gpu_stages: Vec::new(),
            worker_ms: None,
            warm: None,
            reused_decode: None,
            reused_index: None,
            reused_surface: None,
            postprocess: None,
            export_timing: None,
        },
    };
    let inspection = inspect_artifact(spec.task, &artifact, reporter, cancel)?;
    let sha256 = file_io::digest(&artifact.bytes, cancel)?;
    reporter.stage("publishing")?;
    let file = if inspection.review.is_empty() {
        "model.glb"
    } else {
        "review.glb"
    };
    if dir.join("cancel").try_exists()? || client.stop_path(&spec.generation)?.try_exists()? {
        cancel.request_cancel("Cancelled before local publication");
    }
    let local = file_io::write_new(&dir.join(file), &artifact.bytes, cancel)?;
    let (path, issue) = match publish(&spec, &job.id, file, &artifact.bytes, &local, cancel) {
        Ok(path) => (path, None),
        // The verified local copy has committed. Preserve a handle even when
        // cancellation interrupts the optional second destination.
        Err(_) if cancel.is_cancelled() => (
            local,
            Some(JobError::new(
                "cancelled-after-commit",
                "Output copy cancelled. The local result is available.",
                false,
            )),
        ),
        Err(e) => (local, Some(JobError::new("export", format!("{e:#}"), true))),
    };
    let result = JobResult {
        version: 1,
        provider: "teamy-mesh".into(),
        id: job.id.clone(),
        capability: spec.task,
        model: job.model.clone(),
        backend: job.backend,
        geometry_source: job.geometry_source.clone(),
        media_type: "model/gltf-binary".into(),
        handle: job.id.to_string(),
        path,
        sha256,
        review: inspection.review.clone(),
        inspection,
        stage_seconds: artifact.stage_seconds,
        gpu_stages: artifact.gpu_stages,
        worker_ms: artifact.worker_ms,
        warm: artifact.warm,
        reused_decode: artifact.reused_decode,
        reused_index: artifact.reused_index,
        reused_surface: artifact.reused_surface,
        postprocess: artifact.postprocess,
        export_timing: artifact.export_timing,
    };
    replace(&dir.join("result.json"), &result)?;
    Ok((result, issue))
}

fn publish(
    spec: &JobSpec,
    id: &JobId,
    file: &str,
    bytes: &[u8],
    local: &Path,
    cancel: &CancellationScope,
) -> Result<PathBuf> {
    let Some(root) = &spec.output else {
        return Ok(local.to_owned());
    };
    cancel.bail_if_cancelled()?;
    fs::create_dir_all(root)?;
    let folder = root.join(id.checked()?);
    fs::create_dir(&folder).wrap_err("Choose a fresh output folder for this revision")?;
    file_io::write_new(&folder.join(file), bytes, cancel)
        .inspect_err(|_| {
            if let Err(error) = fs::remove_dir(&folder) {
                tracing::warn!(%error,"Unable to release newly created output directory");
            }
        })
        .wrap_err_with(|| format!("Local copy retained at {}", local.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::Settings;
    use crate::sdk::read_record;
    #[test]
    fn post_job_commit_is_owed_after_parent_cancellation() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let client = Client::at(folder.path())?;
        let id = JobId::new();
        let sibling = JobId::new();
        client.set_queue(&[id.clone(), sibling.clone()])?;
        let mut state = WorkerStatus {
            active: Some(id.clone()),
            running: true,
            ..WorkerStatus::default()
        };
        CancellationToken::new().with_scope(|parent| -> Result<()> {
            parent.request_cancel("test cancellation");
            finish_job(
                &client,
                &mut state,
                &client.home.join("stop"),
                &id,
                None,
                &parent,
            )?;
            Ok(())
        })?;
        let committed: WorkerStatus = read_record(&client.home.join("worker.json"))?;
        assert!(committed.stopping);
        assert!(committed.active.is_none());
        assert_eq!(client.queue()?, vec![sibling]);
        Ok(())
    }
    #[test]
    fn shutdown_records_job_failures_and_still_drains_siblings() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let client = Client::at(folder.path())?;
        let _owner = try_acquire(&client.home.join("worker.lock"))?.expect("test owner");
        let mut state = WorkerStatus {
            generation: JobId::new().to_string(),
            running: true,
            backend: Backend::Inspect,
            ..WorkerStatus::default()
        };
        let path = client.home.join("worker.json");
        let stop = client.stop_path(&state.generation)?;
        replace(&path, &state)?;
        fs::write(&stop, [])?;
        let missing = JobId::new();
        let good = JobId::new();
        let dir = client.job_dir(&good)?;
        fs::create_dir_all(&dir)?;
        let spec = JobSpec {
            task: Task::InspectMesh,
            settings: Settings::default(),
            input_sha256: String::new(),
            output: None,
            created_utc_ms: 0,
            generation: state.generation.clone(),
            recovery_id: None,
            geometry_source: None,
        };
        replace(&dir.join("request.json"), &spec)?;
        client.save(&JobSnapshot::new(good.clone(), &spec, 123))?;
        client.set_queue(&[missing.clone(), good.clone()])?;
        let _ = shutdown(&client, &mut state, &path, &stop, None)
            .expect_err("failed record propagated");
        let committed: WorkerStatus = read_record(&path)?;
        assert!(!committed.running);
        assert!(
            committed
                .reason
                .as_deref()
                .is_some_and(|why| why.contains(&missing.to_string()))
        );
        assert_eq!(client.queue()?, Vec::<JobId>::new());
        assert_eq!(client.status(&good)?.state, JobState::Cancelled);
        assert!(!stop.try_exists()?);
        Ok(())
    }
}
