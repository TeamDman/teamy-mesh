use super::Action;
use super::ExportTarget;
use super::Page;
use super::Resource;
use super::Setup;
use super::Snapshot;
use super::Studio;
use crate::asset::Asset;
use crate::asset::ExportReceipt;
use crate::asset::SourceImage;
use crate::model::kandinsky::Inputs;
use crate::preview::Camera;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::GpuAdmission;
use crate::sdk::JobId;
use crate::sdk::JobVolume;
use crate::sdk::ModelProfile;
use crate::sdk::NativeStage;
use crate::sdk::Request;
use crate::sdk::RetryMode;
use crate::sdk::Settings;
use crate::sdk::Task;
use crate::sdk::read_record;
use crate::sdk::replace;
use crate::sdk::try_acquire;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::env;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

impl Client {
    /// # Errors
    /// Rejects corrupt persisted tab state without silently discarding it.
    pub fn saved_studio(&self) -> Result<Studio> {
        let file = self.home.join("studio.json");
        let studio: Studio = if file.try_exists()? {
            read_record(&file)?
        } else {
            Studio::default()
        };
        studio.validate()?;
        Ok(studio)
    }
    /// Run a semantic session operation with no GUI, optionally checking the expected revision.
    ///
    /// # Errors
    /// A live owner, stale revision or failed operation leaves the last saved session intact.
    pub fn edit_studio(
        &self,
        action: Action,
        revision: Option<u64>,
        cancel: &CancellationScope,
    ) -> Result<Snapshot> {
        fs::create_dir_all(&self.home)?;
        let _gate = try_acquire(&self.home.join("studio.lock"))?
            .ok_or_else(|| eyre!("This session has a live owner. Use window list and --window"))?;
        let mut studio = self.saved_studio()?;
        ensure!(
            revision.is_none_or(|r| r == studio.revision),
            "Stale session revision. Read the current snapshot first"
        );
        if let Action::Pair(faces) = &action {
            // Live windows instead resolve the pair on their displayed mesh
            // before committing the new revision.
            studio
                .current()
                .open_glb(self, cancel)?
                .0
                .overlap_pair(*faces)?;
        }
        let notice = apply(self, &mut studio, action, cancel)?;
        replace(&self.home.join("studio.json"), &studio)?;
        snapshot(self, studio, notice, cancel)
    }
    pub(crate) fn source_for(&self, id: &JobId) -> Result<PathBuf> {
        Ok(self.job_dir(id)?.join("source"))
    }
}

pub(crate) fn snapshot(
    client: &Client,
    mut studio: Studio,
    notice: Option<String>,
    cancel: &CancellationScope,
) -> Result<Snapshot> {
    let jobs = client.list(cancel)?;
    for tab in &mut studio.tabs {
        if let Some(id) = &tab.resource.job
            && let Some(job) = jobs.iter().find(|j| j.id == *id)
            && let Some(result) = &job.result
        {
            tab.resource.glb = Some(client.retained_path(result)?);
        }
    }
    let tab = studio.current();
    let setup = if tab.page == Page::Setup {
        Some(Setup::read(
            client.home(),
            client.configuration()?,
            tab.settings,
        ))
    } else {
        None
    };
    Ok(Snapshot {
        setup,
        studio,
        worker: client.worker_status()?,
        jobs,
        notice,
    })
}

fn load_job(client: &Client, studio: &mut Studio, id: &JobId) -> Result<()> {
    let record = client.status(id)?;
    let glb = record
        .result
        .as_ref()
        .map(|r| client.retained_path(r))
        .transpose()?;
    let image = if record.capability == Task::GenerateMesh {
        Some(client.source_for(id)?)
    } else {
        None
    };
    studio.open(
        Resource {
            job: Some(id.clone()),
            volume: None,
            image,
            glb,
        },
        false,
    );
    studio.tab().settings = record.settings;
    studio.tab().output = client.spec(id)?.output;
    studio.tab().navigate(Page::Viewport);
    Ok(())
}

fn validate(resource: &Resource, cancel: &CancellationScope) -> Result<()> {
    if let Some(source) = &resource.image {
        SourceImage::open(source, cancel)?;
    }
    if let Some(path) = &resource.volume {
        JobVolume::read(path, cancel)?;
    }
    if let Some(glb) = &resource.glb {
        Asset::open(glb, cancel)?.inspect(cancel)?;
    }
    Ok(())
}

/// The same cold-start estimate appears in headless and native sessions.
pub(crate) fn gpu_message(
    client: &Client,
    settings: Settings,
    cancel: &CancellationScope,
) -> Result<String> {
    if settings.profile == ModelProfile::Kandinsky3d {
        use crate::model::kandinsky::Component;
        let sample = client.kandinsky_native_capacity(Component::Geometry, cancel)?;
        return Ok(format!(
            "Kandinsky3D · {} MiB free · {} MiB required including {} MiB safety · {}",
            sample.board_free_mib,
            sample.required_free_mib,
            sample.safety_mib,
            if let Some(blocker) = sample.blocker {
                blocker.to_string()
            } else if sample.room_for_cold_start {
                "Capacity available".to_owned()
            } else {
                "Wait for capacity".to_owned()
            }
        ));
    }
    let worker = client.worker_status()?;
    if worker.running && worker.backend.cuda() {
        let native = client.native_admission(NativeStage::Pipeline, cancel)?;
        return Ok(format!("GPU check · {}", gpu_summary(&native)));
    }
    let request = settings.for_backend(Backend::Reference);
    let reference = client.gpu_admission(request.variant, request.exporter, cancel)?;
    let message = format!("GPU check · {}", gpu_summary(&reference));
    if worker.running {
        return Ok(message);
    }
    // The native pipeline is fixed to Turbo. Show both cold-start estimates
    // before selection without changing the tab or starting a worker.
    let native = client.native_admission(NativeStage::Pipeline, cancel)?;
    Ok(format!("{message}\n{}", gpu_summary(&native)))
}

fn gpu_summary(estimate: &GpuAdmission) -> String {
    let label = if estimate.eligible {
        "Capacity available".to_owned()
    } else if estimate.free_mib < estimate.required_free_mib {
        format!(
            "Short by {} MiB",
            estimate.required_free_mib - estimate.free_mib
        )
    } else {
        estimate
            .reason
            .clone()
            .unwrap_or_else(|| "GPU unavailable".to_owned())
    };
    let source = if estimate.native_stage.is_some() {
        "Native CUDA"
    } else {
        "Reference"
    };
    format!(
        "{source} · {} / {} · {label}\n{} MiB free · {} MiB needed at startup, including {} MiB safety and {} MiB pending",
        estimate.variant.name(),
        estimate.exporter.name(),
        estimate.free_mib,
        estimate.required_free_mib,
        estimate.safety_mib,
        estimate.pending_mib
    )
}

/// Both the synchronous SDK and the asynchronous Setup controls use this transition.
pub(crate) fn change_worker(
    client: &Client,
    start: Option<Backend>,
    cancel: &CancellationScope,
) -> Result<&'static str> {
    if let Some(backend) = start {
        client.start(Path::new(&env::current_exe()?), backend, 4, 90, cancel)?;
        Ok("Worker ready")
    } else {
        client.stop(cancel)?;
        Ok("Worker stopped")
    }
}

fn select_pair(client: &Client, studio: &mut Studio, faces: [usize; 2]) -> Result<()> {
    ensure!(faces[0] != faces[1], "Choose two distinct faces");
    let tab = studio.tab();
    if tab.resource.glb.is_none() {
        let job = tab
            .resource
            .job
            .as_ref()
            .ok_or_else(|| eyre!("Open a GLB first"))?;
        tab.resource.glb = Some(client.retained_path(&client.result(job)?)?);
    }
    tab.pair = Some(faces);
    tab.navigate(Page::Overlaps);
    Ok(())
}

fn prepare_image(studio: &mut Studio, cancel: &CancellationScope) -> Result<String> {
    let current = studio.current();
    ensure!(
        current.settings.profile == ModelProfile::Kandinsky3d,
        "Select Kandinsky3D for native image preparation"
    );
    ensure!(
        current.page != Page::Cutout,
        "Save the cutout as an input before preparing it"
    );
    let path = current
        .resource
        .image
        .as_deref()
        .ok_or_else(|| eyre!("Choose a transparent PNG first"))?;
    let image = SourceImage::open(path, cancel)?;
    let report = Inputs::prepare(&image, cancel)?.report;
    let notice = format!(
        "Input prepared · {} coarse and {} detail tokens",
        report.coarse.tokens, report.detail.tokens
    );
    studio.tab().prepared = Some(report);
    Ok(notice)
}

fn select_image(studio: &mut Studio, path: PathBuf, cancel: &CancellationScope) -> Result<()> {
    let resource = Resource::paths(Some(path), None)?;
    validate(&resource, cancel)?;
    if studio.current().resource.job.is_some() {
        studio.open(resource, false);
    } else {
        studio.tab().resource = resource;
        studio.tab().prepared = None;
        studio.tab().comparison = None;
        studio.tab().pair = None;
        studio.tab().camera = Camera::default();
    }
    studio.tab().navigate(Page::Viewport);
    Ok(())
}

fn submit_selection(
    client: &Client,
    studio: &mut Studio,
    cancel: &CancellationScope,
) -> Result<()> {
    let current = studio.current();
    ensure!(
        current.page != Page::Cutout,
        "Save the cutout as an input or return to the model before generating"
    );
    let image = current
        .resource
        .image
        .as_ref()
        .ok_or_else(|| eyre!("Choose a transparent PNG first"))?;
    let settings = current
        .settings
        .for_backend(client.worker_status()?.backend);
    let mut request = Request::generate(image, settings);
    request.output.clone_from(&current.output);
    let prepared = current.prepared.clone();
    let job = if let Some(report) = &prepared {
        client.submit_verified(request, &report.source_sha256, cancel)?
    } else {
        client.submit(request, cancel)?
    };
    load_job(client, studio, &job.id)?;
    studio.tab().prepared = prepared;
    Ok(())
}

pub(crate) fn apply(
    client: &Client,
    studio: &mut Studio,
    action: Action,
    cancel: &CancellationScope,
) -> Result<Option<String>> {
    cancel.bail_if_cancelled()?;
    let mut notice = None;
    let duplicate = matches!(action, Action::Duplicate(_));
    match action {
        Action::New => studio.open(Resource::default(), true),
        Action::Demo => {
            let resource = Resource::example(client)?;
            validate(&resource, cancel)?;
            studio.open(resource, false);
            studio.tab().navigate(Page::Viewport);
        }
        Action::Compare(request) => request.apply(studio, client, cancel)?,
        Action::Open(resource) | Action::Duplicate(resource) => {
            ensure!(resource.job.is_none(), "Open a revision by its job ID");
            let resource = Resource::files(resource.image, resource.glb, resource.volume)?;
            validate(&resource, cancel)?;
            let grid = resource.volume.is_some() && resource.glb.is_none();
            studio.open(resource, duplicate);
            if grid {
                studio.tab().navigate(Page::Volume);
            }
        }
        Action::Select(id) => studio.select(&id)?,
        Action::CloseTab(id) => studio.close(&id)?,
        Action::Navigate(page) => studio.tab().navigate(page),
        Action::Back => studio.tab().history(false),
        Action::Forward => studio.tab().history(true),
        Action::Controls(mode) => studio.tab().controls = mode,
        Action::Pair(faces) => select_pair(client, studio, faces)?,
        Action::ClearPair => studio.tab().pair = None,
        Action::Settings(settings) => {
            let tab = studio.tab();
            if tab.settings.profile != settings.profile {
                tab.prepared = None;
            }
            tab.settings = settings.validate()?;
        }
        Action::Camera(camera) => studio.tab().camera = camera.validate()?,
        Action::Cutout(change) => notice = change.apply(studio, cancel)?,
        Action::Image(path) => select_image(studio, path, cancel)?,
        Action::Folder(path) => {
            let path = absolute(path)?;
            ensure!(
                !path.try_exists()? || path.is_dir(),
                "Output must be a folder"
            );
            studio.tab().output = Some(path);
        }
        Action::ClearFolder => studio.tab().output = None,
        Action::Job(id) => load_job(client, studio, &id)?,
        Action::JobSetup(id) => {
            load_job(client, studio, &id)?;
            studio.tab().navigate(Page::Setup);
        }
        Action::AddTextures(id) => {
            let job = client.add_textures(&id, cancel)?;
            load_job(client, studio, &job.id)?;
            notice = Some("Texture revision queued from saved geometry".into());
        }
        Action::Prepare => notice = Some(prepare_image(studio, cancel)?),
        Action::Generate => {
            submit_selection(client, studio, cancel)?;
            notice = Some("Generation queued".into());
        }
        Action::Retry(id) => {
            let job = client.retry(&id, cancel)?;
            load_job(client, studio, &job.id)?;
            notice = Some("New revision queued".into());
        }
        Action::StartOver(id) => {
            let job = client.retry_with_mode(&id, RetryMode::Fresh, cancel)?;
            load_job(client, studio, &job.id)?;
            notice = Some("Queued from the saved source without checkpoints".into());
        }
        Action::Cancel(id) => {
            let job = client.cancel(&id, cancel)?;
            notice = Some(job.state.name().into());
        }
        Action::Export(target) => notice = Some(export(client, studio, &target, cancel)?),
        Action::Configure(change) => {
            notice = Some(change.apply(client, studio.current().settings, cancel)?);
        }
        Action::Admission => notice = Some(gpu_message(client, studio.current().settings, cancel)?),
        Action::Start(backend) => {
            if backend.generates() {
                studio.current().settings.profile.require_worker(backend)?;
            }
            notice = Some(change_worker(client, Some(backend), cancel)?.into());
        }
        Action::Stop => notice = Some(change_worker(client, None, cancel)?.into()),
        Action::Refresh => {
            return Ok(None);
        }
    }
    studio.advance()?;
    Ok(notice)
}

fn export(
    client: &Client,
    studio: &Studio,
    target: &ExportTarget,
    cancel: &CancellationScope,
) -> Result<String> {
    ensure!(
        !matches!(studio.current().page, Page::Volume | Page::Cutout),
        "Open the final viewport before exporting a GLB or map"
    );
    let glb = studio
        .current()
        .resource
        .glb
        .as_deref()
        .ok_or_else(|| eyre!("No GLB is selected"))?;
    let report = if let Some(id) = &studio.current().resource.job {
        client.export(id, &target.output, target.part, cancel)?
    } else {
        ExportReceipt::export(glb, &target.output, target.part, cancel)?
    };

    Ok(format!(
        "Saved {}",
        report
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
    ))
}
