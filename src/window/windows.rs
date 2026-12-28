use super::Launch;
use super::Operation;
use super::Reply;
use super::Request;
use super::Window;
use crate::detached;
use crate::file_io;
use crate::sdk::Client;
use crate::sdk::JobId;
use crate::sdk::acquire;
use crate::sdk::owner_alive;
use crate::sdk::read_record;
use crate::sdk::replace;
use eyre::Result;
use eyre::bail;
use eyre::ensure;
use eyre::eyre;
use std::fs::File;
use std::fs::{self};
use std::io::ErrorKind;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;
use uuid::Uuid;

#[derive(Clone, Debug)]
pub struct Windows {
    pub(crate) home: PathBuf,
    root: PathBuf,
}
impl Windows {
    #[must_use]
    pub fn new(client: &Client) -> Self {
        Self {
            home: client.home().to_owned(),
            root: client.home().join("windows"),
        }
    }
    pub(crate) fn dir(&self, id: &str) -> Result<PathBuf> {
        let valid = id.parse::<JobId>()?;
        Ok(self.root.join(valid.checked()?))
    }
    fn alive(dir: &Path) -> Result<bool> {
        let lock = dir.join("owner.lock");
        owner_alive(&lock)
    }
    /// # Errors
    /// Missing or stale targets are never replaced with another window.
    pub fn snapshot(&self, id: &str) -> Result<Window> {
        let dir = self.dir(id)?;
        ensure!(Self::alive(&dir)?, "Window {id} is closed or stale");
        let window: Window = read_record(&dir.join("window.json"))?;
        ensure!(window.id == id, "Window registration mismatch");
        Ok(window)
    }
    /// # Errors
    /// Returns any non-transient directory or registration error.
    pub fn list(&self) -> Result<Vec<Window>> {
        let mut result = Vec::new();
        if !self.root.try_exists()? {
            return Ok(result);
        }
        for d in fs::read_dir(&self.root)? {
            let entry = d?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let dir = entry.path();
            if !dir.join("window.json").try_exists()? || !Self::alive(&dir)? {
                continue;
            }
            let id = entry.file_name().to_string_lossy().into_owned();
            match self.snapshot(&id) {
                Ok(state) => result.push(state),
                Err(e) if Self::alive(&dir)? => return Err(e),
                Err(_) => {}
            }
        }
        result.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(result)
    }
    /// Start an independent live viewport and wait for its first registration.
    ///
    /// # Errors
    /// The owner detaches only after launch. Failure and timeout preserve the diagnostic.
    pub fn open(&self, exe: &Path, options: &Launch, cancel: &CancellationScope) -> Result<Window> {
        let geometry = options.geometry.validate()?;
        ensure!(
            options.headless || (geometry.scale - 1.).abs() < f32::EPSILON,
            "Native scale follows the display"
        );
        let id = Uuid::new_v4().simple().to_string();
        let dir = self.dir(&id)?;
        fs::create_dir_all(&dir)?;
        let log = dir.join("window.log");
        let mut command = Command::new(exe);
        command
            .env("TEAMY_MESH_HOME", &self.home)
            .env("TEAMY_MESH_WINDOW", &id)
            .args([
                "gui",
                "--isolated",
                "--width",
                &geometry.width.to_string(),
                "--height",
                &geometry.height.to_string(),
                "--scale",
                &geometry.scale.to_string(),
            ]);
        if options.headless {
            command.arg("--headless");
        }
        if options.demo {
            command.arg("--demo");
        }
        if let Some(image) = &options.resource.image {
            command.arg("--image").arg(image);
        }
        if let Some(glb) = &options.resource.glb {
            command.arg("--glb").arg(glb);
        }
        if let Some(path) = &options.resource.volume {
            command.arg("--volume").arg(path);
        }
        if let Some(out) = &options.output {
            command.arg("--output").arg(out);
        }
        command.env_remove("TEAMY_MESH_GENERATION");
        let mut child = detached::spawn(&mut command, &log, false)?;
        let start = Instant::now();
        loop {
            if let Some(status) = child.try_wait()? {
                bail!(
                    "Window startup failed ({status}): {}",
                    fs::read_to_string(log)
                        .unwrap_or_else(|e| format!("No window diagnostic ({e})"))
                        .trim()
                );
            }
            if dir.join("window.json").try_exists()? && Self::alive(&dir)? {
                return self.snapshot(&id);
            }
            if cancel.is_cancelled() || start.elapsed() > Duration::from_secs(45) {
                File::create_new(dir.join("abandon"))?;
                cancel.bail_if_cancelled()?;
                bail!("Window {id} startup timed out. Close requested");
            }
            thread::sleep(Duration::from_millis(80));
        }
    }
    /// Send one typed effect to an explicit live session. Captures are returned as PNG bytes
    /// to the requesting process and published there without overwriting a destination.
    ///
    /// # Errors
    /// Fails on stale owner, stale revision, action, capture, output or transport error.
    pub fn send(
        &self,
        request: &Request,
        destination: Option<&Path>,
        cancel: &CancellationScope,
    ) -> Result<Window> {
        let dir = self.dir(&request.window)?;
        ensure!(
            Self::alive(&dir)?,
            "Window {} is closed or stale",
            request.window
        );
        ensure!(
            matches!(request.operation, Operation::Capture) == destination.is_some(),
            "Captures require exactly one output path"
        );
        let _gate = acquire(&dir.join("client.lock"), cancel)?;
        ensure!(Self::alive(&dir)?, "Window has closed");
        let id = Uuid::new_v4().simple().to_string();
        let input = dir.join("inbox").join(format!("{id}.json"));
        let reply = dir.join(format!("{id}.reply"));
        replace(&input, request)?;
        let start = Instant::now();
        loop {
            if reply.try_exists()? {
                let result: Reply = read_record(&reply)?;
                fs::remove_file(&reply)?;
                if let Some(error) = result.error {
                    bail!("{error}");
                }
                let state = result.window.ok_or_else(|| eyre!("Missing window reply"))?;
                ensure!(state.id == request.window, "Wrong live target");
                if let Some(path) = destination {
                    let png = dir.join(format!("{id}.png"));
                    let result = file_io::read(&png, cancel)
                        .and_then(|bytes| file_io::write_new(path, &bytes, cancel));
                    fs::remove_file(png)?;
                    result?;
                }
                return Ok(state);
            }
            if cancel.is_cancelled() || start.elapsed() > Duration::from_secs(90) {
                match fs::remove_file(&input) {
                    Ok(()) => {
                        bail!("Request withdrawn before dispatch");
                    }
                    Err(e) if e.kind() == ErrorKind::NotFound => {
                        bail!("Request already dispatched. Check the window state before retrying");
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            ensure!(
                Self::alive(&dir)? || reply.try_exists()?,
                "Window closed before acknowledging the action"
            );
            thread::sleep(Duration::from_millis(30));
        }
    }
}
