use super::Backend;
use super::Client;
use super::WorkerStatus;
use super::native_command;
use super::owner_alive;
use super::read_record;
use super::replace;
use crate::detached;
use eyre::Result;
use eyre::WrapErr;
use eyre::bail;
use eyre::ensure;
use std::fs;
use std::fs::File;
use std::io::ErrorKind;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;
use uuid::Uuid;

/// The starter's timeout and an independent stop request can arrive together.
/// Both target the same generation. Never truncate a marker, follow a symlink
/// or suppress unexpected filesystem errors.
fn signal_stop(path: &Path) -> Result<()> {
    match File::create_new(path) {
        Ok(_) => Ok(()),
        Err(error)
            if error.kind() == ErrorKind::AlreadyExists
                && fs::symlink_metadata(path)?.is_file() =>
        {
            Ok(())
        }
        Err(error) => Err(error.into()),
    }
}

impl Client {
    /// Launch an explicit local Mesh executable. A read, a help request or a submission never calls this.
    ///
    /// # Errors
    /// Reports concurrent owners, invalid settings, launch failure or failed readiness.
    pub fn start(
        &self,
        exe: &Path,
        backend: Backend,
        capacity: usize,
        idle_seconds: u64,
        cancel: &CancellationScope,
    ) -> Result<WorkerStatus> {
        ensure!(capacity > 0, "Queue capacity must be positive");
        fs::create_dir_all(&self.home)?;
        let _starter = super::try_acquire(&self.home.join("startup.lock"))?
            .ok_or_else(|| eyre::eyre!("Another Mesh worker is starting"))?;
        let generation = Uuid::new_v4().simple().to_string();
        let log = self.home.join(format!("worker-{generation}.log"));
        let mut child = {
            let _gate = self.gate(cancel)?;
            ensure!(
                !self.worker_status()?.running,
                "A Mesh worker already owns this profile"
            );
            let idle = backend.native();
            let mut command = if idle {
                native_command(exe)?
            } else {
                Command::new(exe)
            };
            if backend == Backend::NativeKandinsky {
                command.envs(super::native_command::CUDA_ENVIRONMENT);
            }
            command
                .args([
                    "worker",
                    "serve",
                    "--backend",
                    backend.name(),
                    "--capacity",
                    &capacity.to_string(),
                    "--idle-seconds",
                    &idle_seconds.to_string(),
                ])
                .env("TEAMY_MESH_HOME", &self.home)
                .env("TEAMY_MESH_GENERATION", &generation)
                .env_remove("TEAMY_MESH_WINDOW");
            detached::spawn(&mut command, &log, idle).wrap_err("Starting Mesh worker")?
        };
        let started = Instant::now();
        loop {
            if let Some(status) = child.try_wait()? {
                let reason = fs::read_to_string(&log)
                    .unwrap_or_else(|err| format!("Cannot read worker diagnostic: {err}"));
                bail!(
                    "Worker exited before readiness ({status}): {}",
                    reason.trim()
                );
            }
            let current = self.worker_status()?;
            if current.running && current.generation == generation && !current.stopping {
                return Ok(current);
            }
            if started.elapsed() > Duration::from_secs(60) || cancel.is_cancelled() {
                let stop_path = self.stop_path(&generation)?;
                signal_stop(&stop_path)?;
                let wait = Instant::now();
                while child.try_wait()?.is_none() && wait.elapsed() < Duration::from_secs(5) {
                    thread::sleep(Duration::from_millis(100));
                }
                cancel.bail_if_cancelled()?;
                bail!(
                    "Worker readiness timed out. Stop requested for session {generation}. Check worker status"
                );
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    pub(crate) fn stop_path(&self, generation: &str) -> Result<PathBuf> {
        let id = generation.parse::<super::JobId>()?;
        Ok(self.home.join(format!("stop-{id}")))
    }

    // A health query can only say that a profile no longer has a live owner.
    // A stop request additionally needs the retiring owner's final record. The
    // caller holds the queue gate, so a replacement cannot publish mid-read.
    fn shutdown_receipt(&self, generation: &str) -> Result<Option<WorkerStatus>> {
        let mut receipt: WorkerStatus = read_record(&self.home.join("worker.json"))?;
        ensure!(
            receipt.generation == generation,
            "Worker changed before shutdown was confirmed for {generation}"
        );
        if owner_alive(&self.home.join("worker.lock"))? {
            return Ok(None);
        }
        ensure!(
            !receipt.running && receipt.active.is_none() && receipt.loaded.is_none(),
            "Worker {generation} exited without acknowledging shutdown. Check the worker log"
        );
        if let Some(issue) = &receipt.reason {
            bail!("{issue}");
        }
        receipt.stopping = false;
        Ok(Some(receipt))
    }

    /// Ask this profile's worker to retire its own runtime and wait for acknowledgement.
    ///
    /// # Errors
    /// Reports cancellation, lost acknowledgement or an uncertain worker shutdown.
    pub fn stop(&self, cancel: &CancellationScope) -> Result<WorkerStatus> {
        let generation = {
            let _gate = self.gate(cancel)?;
            let mut current = self.worker_status()?;
            if !current.running {
                return Ok(current);
            }
            let path = self.stop_path(&current.generation)?;
            signal_stop(&path)?;
            current.stopping = true;
            replace(&self.home.join("worker.json"), &current)?;
            current.generation
        };
        let start = Instant::now();
        loop {
            cancel.bail_if_cancelled()?;
            {
                let _gate = self.gate(cancel)?;
                if let Some(status) = self.shutdown_receipt(&generation)? {
                    return Ok(status);
                }
            }
            ensure!(
                start.elapsed() < Duration::from_secs(75),
                "Worker has not confirmed shutdown, inspect the worker log"
            );
            thread::sleep(Duration::from_millis(125));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shutdown_needs_a_matching_clean_receipt_and_the_released_lease() -> Result<()> {
        use crate::sdk::try_acquire;
        let root = tempfile::tempdir()?;
        let client = Client::at(root.path())?;
        let path = root.path().join("worker.json");
        let mut status = WorkerStatus {
            running: true,
            stopping: true,
            generation: "test".to_owned(),
            ..WorkerStatus::default()
        };
        replace(&path, &status)?;
        let _ = client
            .shutdown_receipt("test")
            .expect_err("Owner disappeared without finalizing");
        status.running = false;
        status.reason = Some("Unconfirmed reference exit".to_owned());
        replace(&path, &status)?;
        let _ = client
            .shutdown_receipt("test")
            .expect_err("Preserve unconfirmed shutdown");
        status.reason = None;
        replace(&path, &status)?;
        let _ = client
            .shutdown_receipt("other")
            .expect_err("Different generation");
        let held = try_acquire(&root.path().join("worker.lock"))?.expect("Fixture lease");
        assert!(client.shutdown_receipt("test")?.is_none());
        drop(held);
        let receipt = client.shutdown_receipt("test")?.expect("Final receipt");
        assert_eq!(receipt.generation, "test");
        assert!(!receipt.stopping);
        Ok(())
    }

    #[test]
    fn concurrent_stop_writers_share_one_marker() -> Result<()> {
        let home = tempfile::tempdir()?;
        let marker = home.path().join("marker");
        thread::scope(|scope| -> Result<()> {
            let other = scope.spawn(|| signal_stop(&marker));
            signal_stop(&marker)?;
            other
                .join()
                .map_err(|payload| eyre::eyre!("Concurrent stop failed: {payload:?}"))??;
            Ok(())
        })?;
        fs::write(&marker, b"existing")?;
        signal_stop(&marker)?;
        assert_eq!(fs::read(&marker)?, b"existing");
        assert!(signal_stop(home.path()).is_err());
        Ok(())
    }
}
