//! Own a single bounded-lifetime CUDA child. Reuse its context only.
//! Each operator reopens its weights and empties the allocator on return.
use super::cuda_child;
use super::cuda_mailbox::endpoint;
use super::cuda_stage::CudaStage;
use super::native_job::NativeJob;
use super::session_protocol::Call;
use super::session_protocol::Reply;
use super::session_protocol::leaf;
use crate::file_io;
use crate::sdk::Client;
use crate::sdk::read_record;
use crate::sdk::replace;
use crate::sdk::try_acquire;
use eyre::Result;
use eyre::WrapErr;
use eyre::bail;
use eyre::ensure;
use eyre::eyre;
use std::fs::File;
use std::path::Path;
use std::path::PathBuf;
use std::process::Child;
use std::process::ExitStatus;
use std::process::Stdio;
use std::thread;
use std::time::Duration;
use std::time::Instant;

pub(super) struct DeviceSession {
    child: Child,
    _owner: File,
    root: PathBuf,
    turn: usize,
    closed: bool,
}

impl DeviceSession {
    pub(super) fn start(client: &Client, job: &NativeJob<'_>) -> Result<Self> {
        let root = job.root;
        let owner = try_acquire(&root.join("session-parent.lock"))?
            .ok_or_else(|| eyre!("CUDA session already owned"))?;
        let mut cmd = cuda_child::command(client, root, CudaStage::Dino)?;
        let child = cmd
            .args(["model", "cuda-session", "--root", leaf(root)?])
            .stdout(Stdio::null())
            .stderr(File::create_new(root.join("session.log"))?)
            .spawn()
            .wrap_err("Starting CUDA session")?;
        Ok(Self {
            child,
            _owner: owner,
            root: root.to_owned(),
            turn: 0,
            closed: false,
        })
    }

    pub(super) fn pid(&self) -> u32 {
        self.child.id()
    }

    fn unexpected(&self, status: ExitStatus) -> eyre::Report {
        let details = cuda_child::diagnostic(&self.root.join("session.log"));
        eyre!("CUDA session exited ({status}). {details}")
    }

    fn exchange(&mut self, job: &NativeJob<'_>, root: &Path, stage: CudaStage) -> Result<Vec<u8>> {
        let call = Call::new(root, stage, job.cancel)?;
        let request = self.root.join(format!("session-{}.call", self.turn));
        let reply_path = self.root.join(format!("session-{}.reply", self.turn));
        replace(&request, &call)?;
        loop {
            let status = self.child.try_wait()?;
            cuda_child::forward(job, root, stage)?;
            job.cancel.bail_if_cancelled()?;
            if let Some(status) = status {
                return Err(self.unexpected(status));
            }
            if reply_path.try_exists()? {
                let reply: Reply = read_record(&reply_path)?;
                ensure!(
                    reply.position == call.position && reply.pid == self.pid(),
                    "Reply for a different CUDA process or stage"
                );
                let bytes = file_io::read_limited(
                    &endpoint(root, stage, "json"),
                    4 * 1024 * 1024,
                    job.cancel,
                )?;
                ensure!(
                    file_io::digest(&bytes, job.cancel)? == reply.sha256,
                    "CUDA session reply changed"
                );
                // Capture the last durable step even if it arrived between
                // the loop's progress read and the response marker.
                cuda_child::forward(job, root, stage)?;
                self.turn += 1;
                return Ok(bytes);
            }
            thread::sleep(Duration::from_millis(90));
        }
    }

    pub(super) fn execute(
        &mut self,
        job: &NativeJob<'_>,
        root: &Path,
        stage: CudaStage,
    ) -> Result<Vec<u8>> {
        ensure!(
            self.root == job.root && !self.closed,
            "Inactive or unrelated CUDA session"
        );
        match self.exchange(job, root, stage) {
            Ok(bytes) => Ok(bytes),
            Err(error) => {
                self.signal();
                cuda_child::retire(&mut self.child, job, root, stage)
                    .wrap_err("Waiting for session cancellation")?;
                self.closed = true;
                Err(error)
            }
        }
    }

    fn signal(&self) {
        if let Err(e) = File::create_new(self.root.join("session-close")) {
            tracing::warn!(error=%e,"Unable to signal CUDA session shutdown");
        }
    }

    pub(super) fn finish(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.signal();
        let started = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait()? {
                self.closed = true;
                if !status.success() {
                    return Err(self.unexpected(status));
                }
                return Ok(());
            }
            if started.elapsed() > Duration::from_secs(20) {
                // Only this owned process handle is eligible for the fallback.
                self.child.kill()?;
                let _ = self.child.wait()?;
                self.closed = true;
                bail!("CUDA session exceeded its shutdown deadline");
            }
            thread::sleep(Duration::from_millis(65));
        }
    }
}
impl Drop for DeviceSession {
    fn drop(&mut self) {
        if let Err(e) = self.finish() {
            tracing::warn!(error=%e,"CUDA session shutdown failed");
        }
    }
}
