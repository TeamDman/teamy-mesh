//! The worker dispatches an ordered, finite list of typed operator calls.
//! No arbitrary command line is accepted from the session directory.
use super::cuda_mailbox::CudaMailbox;
use super::cuda_mailbox::endpoint;
use super::session_protocol::Call;
use super::session_protocol::ORDER;
use super::session_protocol::Reply;
use super::session_protocol::SessionTask;
use super::session_protocol::Supervisor;
use super::session_protocol::scratch;
use super::session_scope;
use super::session_weights;
use crate::file_io;
use crate::reference::GpuLease;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::Task;
use crate::sdk::owner_alive;
use crate::sdk::read_record;
use crate::sdk::replace;
use crate::sdk::try_acquire;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::path::PathBuf;
use std::process;
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

impl Supervisor<'_> {
    fn confirm(&self, generation: &str) -> Result<()> {
        let worker = self.client.worker_status()?;
        ensure!(
            worker.running
                && !worker.stopping
                && worker.backend == Backend::NativeCudaSession
                && worker.generation == generation
                && worker.active.as_ref() == Some(self.id)
                && owner_alive(&self.root.join("session-parent.lock"))?
                && owner_alive(&self.client.home().join("model.lock"))?
                && !self.client.stop_path(generation)?.try_exists()?,
            "CUDA session needs its original active job and worker"
        );
        Ok(())
    }
}

pub(crate) fn serve_session(
    leaf: &str,
    mut dispatch: impl FnMut(SessionTask) -> Result<Vec<u8>>,
    cancel: &CancellationScope,
) -> Result<()> {
    cancel.bail_if_cancelled()?;
    let id = CudaMailbox::parent()?
        .ok_or_else(|| eyre!("Only the active Mesh worker can start a CUDA session"))?;
    let client = Client::local()?;
    let root = scratch(client.home(), leaf, ".native-")?;
    let spec = client.spec(&id)?;
    ensure!(
        spec.task == Task::GenerateMesh,
        "A session needs an active generation"
    );
    let owner = Supervisor {
        client: &client,
        id: &id,
        root: &root,
    };
    owner.confirm(&spec.generation)?;
    let _only = try_acquire(&root.join("session-device.lock"))?
        .ok_or_else(|| eyre!("CUDA session already active"))?;
    let mut next = 0;
    let mut turn = 0;
    let mut decoded: Option<PathBuf> = None;
    let mut last = Instant::now();
    let mut checked = last;
    // Windows mutexes are recursive on the owning thread. All inner pass
    // acquisitions stay on this thread and retain their full cold checks.
    let mut lease = GpuLease::hold_session(&client)?;
    let _parameters = session_weights::Session::open()?;
    loop {
        cancel.bail_if_cancelled()?;
        if root.join("session-close").try_exists()? {
            return Ok(());
        }
        ensure!(
            last.elapsed() < Duration::from_secs(60),
            "CUDA session idle timeout"
        );
        if checked.elapsed() >= Duration::from_millis(250) {
            owner.confirm(&spec.generation)?;
            lease.monitor(cancel)?;
            session_weights::watch()?;
            checked = Instant::now();
        }
        let path = root.join(format!("session-{turn}.call"));
        if !path.try_exists()? {
            thread::sleep(Duration::from_millis(40));
            continue;
        }
        owner.confirm(&spec.generation)?;
        ensure!(turn < ORDER.len(), "Excess CUDA requests");
        let call: Call = read_record(&path)?;
        let stage = call.next(next)?;
        let target = scratch(client.home(), &call.scratch, stage.scratch())?;
        if stage.scratch() == ".decoded-" {
            ensure!(
                decoded.get_or_insert_with(|| target.clone()) == &target,
                "CUDA decoder scratch changed"
            );
        } else {
            ensure!(target == root, "CUDA stage belongs to a different job");
        }
        let task = call.task(&owner, stage, &target, cancel)?;
        client
            .native_admission(stage.into(), cancel)?
            .require("CUDA session pass")?;
        session_weights::advance(stage)?;
        let output = session_scope::run(stage.into(), || dispatch(task))?;
        owner.confirm(&spec.generation)?;
        ensure!(
            !output.is_empty() && output.len() <= 4 * 1024 * 1024,
            "Invalid CUDA reply length"
        );
        let _ = file_io::write_new(&endpoint(&target, stage, "json"), &output, cancel)?;
        let receipt = Reply {
            position: call.position,
            pid: process::id(),
            sha256: file_io::digest(&output, cancel)?,
        };
        replace(&root.join(format!("session-{turn}.reply")), &receipt)?;
        next = call.position + 1;
        turn += 1;
        last = Instant::now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::JobId;
    use crate::sdk::WorkerStatus;

    #[test]
    fn worker_generation_model_and_private_lease_must_all_be_live() -> Result<()> {
        let home = tempfile::tempdir()?;
        let client = Client::at(home.path())?;
        let folder = tempfile::Builder::new()
            .prefix(".native-")
            .tempdir_in(client.home())?;
        let id = JobId::new();
        let owner = Supervisor {
            client: &client,
            id: &id,
            root: folder.path(),
        };
        let mut worker = WorkerStatus {
            backend: Backend::NativeCudaSession,
            running: true,
            generation: JobId::new().to_string(),
            active: Some(id.clone()),
            ..WorkerStatus::default()
        };
        let state = client.home().join("worker.json");
        replace(&state, &worker)?;
        let _worker =
            try_acquire(&client.home().join("worker.lock"))?.expect("private test worker");
        let _model = client.model_lease()?;
        assert!(owner.confirm(&worker.generation).is_err());
        let parent =
            try_acquire(&folder.path().join("session-parent.lock"))?.expect("private test owner");
        owner.confirm(&worker.generation)?;
        assert!(owner.confirm(&JobId::new().to_string()).is_err());
        worker.active = Some(JobId::new());
        replace(&state, &worker)?;
        assert!(owner.confirm(&worker.generation).is_err());
        worker.active = Some(id.clone());
        replace(&state, &worker)?;
        drop(parent);
        assert!(owner.confirm(&worker.generation).is_err());
        Ok(())
    }
}
