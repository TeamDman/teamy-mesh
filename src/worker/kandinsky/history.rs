use super::receipt::Receipt;
use crate::file_io;
use crate::model::kandinsky::Flow;
use crate::sdk::Client;
use crate::sdk::GeometrySource;
use crate::sdk::GpuStageMemory;
use crate::sdk::JobId;
use crate::sdk::JobSpec;
use crate::worker::Reporter;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

// Only a retry of the same job may consume these private checkpoints. Each
// stage writes into a fresh attempt. A receipt is its last atomic write.
pub(super) struct History<'a> {
    root: PathBuf,
    parent: String,
    reporter: &'a Reporter,
    cancel: &'a CancellationScope,
    pub(super) seconds: BTreeMap<String, f64>,
    pub(super) restored: Vec<&'static str>,
}

fn verify(path: &Path, folder: bool) -> Result<()> {
    #[cfg(windows)]
    use std::os::windows::fs::MetadataExt;
    let m = fs::symlink_metadata(path)?;
    #[cfg(windows)]
    ensure!(
        m.file_attributes() & 0x400 == 0,
        "Redirected job checkpoint"
    );
    ensure!(
        if folder { m.is_dir() } else { m.is_file() },
        "Invalid checkpoint type"
    );
    Ok(())
}

fn subdir(root: &Path, name: &str) -> Result<PathBuf> {
    let path = root.join(name);
    if let Err(e) = fs::create_dir(&path)
        && e.kind() != ErrorKind::AlreadyExists
    {
        return Err(e.into());
    }
    verify(&path, true)?;
    Ok(path)
}

// Include the exact ordered tensor descriptors (shape, type, data SHA).
// TensorInfo::read verifies each payload when the next stage consumes it.
fn signature(path: &Path, names: &[&str], cancel: &CancellationScope) -> Result<String> {
    let mut records = Vec::new();
    for name in names {
        if matches!(
            *name,
            "geometry.glb" | "aligned.png" | "model.glb" | "provenance.json"
        ) {
            let file = path.join(name);
            verify(&file, false)?;
            records.extend(name.as_bytes());
            let bytes = file_io::read(&file, cancel)?;
            records.extend(file_io::digest(&bytes, cancel)?.as_bytes());
            records.push(0);
            continue;
        }
        let metadata = path.join(format!("{name}.json"));
        verify(&metadata, false)?;
        verify(&path.join(format!("{name}.bin")), false)?;
        records.extend(file_io::read_limited(&metadata, 4096, cancel)?);
        records.push(0);
    }
    file_io::digest(&records, cancel)
}

fn resume(root: &Path, steps: u16, cancel: &CancellationScope) -> Result<Option<PathBuf>> {
    let mut best = 0;
    let mut selected = None;
    for file in fs::read_dir(root)? {
        cancel.bail_if_cancelled()?;
        let file = file?;
        if file.file_name().to_string_lossy().parse::<JobId>().is_err() {
            continue;
        }
        verify(&file.path(), true)?;
        for step in (5..steps).step_by(5).rev() {
            if step <= best {
                break;
            }
            let path = file.path().join(format!("step-{step:02}"));
            if !path.try_exists()? {
                continue;
            }
            verify(&path, true)?;
            let metadata = path.join("checkpoint.json");
            if !metadata.try_exists()? {
                continue;
            }
            verify(&metadata, false)?;
            verify(&path.join("state.bin"), false)?;
            // The sampler validates the seed, input identities, trajectory
            // step, dimensions, state digest and finite values before use.
            selected = Some(path);
            best = step;
            break;
        }
    }
    Ok(selected)
}

impl<'a> History<'a> {
    pub(super) fn open(
        client: &Client,
        spec: &JobSpec,
        reporter: &'a Reporter,
        cancel: &'a CancellationScope,
    ) -> Result<Self> {
        let id = spec
            .recovery_id
            .as_ref()
            .ok_or_else(|| eyre!("Missing native recovery id"))?;
        verify(&client.home().join("jobs"), true)?;
        let job = client.job_dir(id)?;
        verify(&job, true)?;
        let first = client.spec(id)?;
        ensure!(
            first.recovery_id.as_ref() == Some(id)
                && first.task == spec.task
                && first.input_sha256 == spec.input_sha256
                && first.settings == spec.settings
                && first.geometry_source == spec.geometry_source,
            "Mismatched retry chain"
        );
        let root = subdir(&job, "kandinsky-v1")?;
        let mut identity = format!(
            "{}:{}:{}",
            spec.input_sha256, spec.settings.seed, spec.settings.kandinsky.triangles
        );
        if let Some(origin) = &spec.geometry_source {
            use std::fmt::Write;
            write!(
                identity,
                ":reuse:{}:{}",
                origin.id.checked()?,
                origin.sha256
            )?;
        }
        let parent = file_io::digest(identity.as_bytes(), cancel)?;
        Ok(Self {
            root,
            parent,
            reporter,
            cancel,
            seconds: BTreeMap::new(),
            restored: vec![],
        })
    }
    /// A texture-only revision reads the original job's internal, immutable
    /// GLB. Never open the external export path or regenerate a missing shape.
    pub(super) fn retained_geometry(
        &mut self,
        client: &Client,
        spec: &JobSpec,
        origin: &GeometrySource,
    ) -> Result<Vec<u8>> {
        let start = Instant::now();
        self.cancel.bail_if_cancelled()?;
        self.reporter
            .stage("Kandinsky3D · checking saved geometry")?;
        verify(&client.job_dir(&origin.id)?, true)?;
        let prior = client.geometry_revision(&origin.id)?;
        ensure!(
            prior.geometry_source.as_ref() == Some(origin)
                && prior.input_sha256 == spec.input_sha256
                && prior.settings == spec.settings,
            "The selected geometry job or its conditioning changed"
        );
        let result = client.result(&origin.id)?;
        let path = client.retained_path(&result)?;
        verify(&path, false)?;
        let bytes = file_io::read(&path, self.cancel)?;
        ensure!(
            result.sha256 == origin.sha256
                && file_io::digest(&bytes, self.cancel)? == origin.sha256,
            "The retained geometry GLB changed"
        );
        self.seconds
            .insert("retained-geometry".into(), start.elapsed().as_secs_f64());
        Ok(bytes)
    }
    pub(super) fn step(
        &mut self,
        name: &'static str,
        outputs: &[&str],
        flow: Option<Flow>,
        run: impl FnOnce(&Path, Option<&Path>) -> Result<GpuStageMemory>,
    ) -> Result<PathBuf> {
        self.record(name, outputs, flow.map(Flow::steps), |output, resume| {
            run(output, resume).map(Some)
        })
    }

    pub(super) fn record(
        &mut self,
        name: &'static str,
        outputs: &[&str],
        steps: Option<u16>,
        run: impl FnOnce(&Path, Option<&Path>) -> Result<Option<GpuStageMemory>>,
    ) -> Result<PathBuf> {
        self.cancel.bail_if_cancelled()?;
        let started = Instant::now();
        let folder = subdir(&self.root, name)?;
        let receipt = folder.join("completed.json");
        let previously_done = receipt.try_exists()?;
        let attempt = if previously_done {
            self.reporter
                .stage(&format!("Kandinsky3D · checking {name}"))?;
            verify(&receipt, false)?;
            let raw = file_io::read_limited(&receipt, 4096, self.cancel)?;
            let prior: Receipt = facet_json::from_slice(&raw)?;
            ensure!(
                prior.parent == self.parent,
                "Mismatched {name} input checkpoint"
            );
            let output = folder.join(prior.attempt.checked()?);
            verify(&output, true)?;
            ensure!(
                signature(&output, outputs, self.cancel)? == prior.signature,
                "Changed {name} checkpoint"
            );
            self.parent = file_io::digest(&raw, self.cancel)?;
            self.restored.push(name);
            output
        } else {
            self.reporter.stage(&format!("Kandinsky3D · {name}"))?;
            let restart = steps
                .map(|stage| resume(&folder, stage, self.cancel))
                .transpose()?
                .flatten();
            let id = JobId::new();
            let output = folder.join(id.checked()?);
            if let Some(gpu) = run(&output, restart.as_deref())? {
                self.reporter.gpu_stage(gpu)?;
            }
            verify(&output, true)?;
            let current = Receipt {
                attempt: id,
                parent: self.parent.clone(),
                signature: signature(&output, outputs, self.cancel)?,
            };
            let raw = facet_json::to_string(&current)?;
            file_io::write_new(&receipt, raw.as_bytes(), self.cancel)?;
            self.parent = file_io::digest(raw.as_bytes(), self.cancel)?;
            output
        };
        let prefix = if previously_done { "restored " } else { "" };
        self.seconds
            .insert(format!("{prefix}{name}"), started.elapsed().as_secs_f64());
        Ok(attempt)
    }
}
