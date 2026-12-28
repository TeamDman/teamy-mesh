use super::command::Command;
use super::effect::Effect;
use super::frame::Frame;
use super::worker_change::WorkerChange;
use crate::asset::Asset;
use crate::asset::SourceImage;
use crate::asset::encode_png;
use crate::file_io;
use crate::preview;
use crate::sdk::Client;
use crate::sdk::replace;
use crate::sdk::take_lease;
use crate::sdk::try_acquire;
use crate::studio::Action;
use crate::studio::Page;
use crate::studio::Resource;
use crate::studio::Snapshot;
use crate::studio::Studio;
use crate::studio::{self};
use crate::window::Launch;
use crate::window::Operation;
use crate::window::Window;
use crate::window::Windows;
use crate::window::{self};
use eframe::egui::Color32;
use eframe::egui::ColorImage;
use eframe::egui::Context;
use eyre::Result;
use eyre::WrapErr;
use eyre::ensure;
use eyre::eyre;
use image::DynamicImage;
use image::RgbaImage;
use std::env;
use std::fs::File;
use std::fs::{self};
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::mpsc::Sender;
use std::sync::mpsc::{self};
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;
use uuid::Uuid;

/// All file reads, request dispatch, model rendering and PNG encoding happen off the UI thread.
pub(super) struct Owner {
    pub frame: Frame,
    client: Client,
    dir: PathBuf,
    _lease: File,
    saved: Option<File>,
    asset: Option<Asset>,
    peer: Option<Asset>,
    closing: bool,
}
fn texture(img: &RgbaImage) -> Arc<ColorImage> {
    Arc::new(ColorImage::from_rgba_unmultiplied(
        [img.width() as usize, img.height() as usize],
        img.as_raw(),
    ))
}
fn thumbnail(img: &DynamicImage, max: u32) -> Arc<ColorImage> {
    texture(&img.thumbnail(max, max).into_rgba8())
}

impl Owner {
    pub(super) fn new(options: Launch, cancel: &CancellationScope) -> Result<Self> {
        let client = Client::local()?;
        let id =
            env::var("TEAMY_MESH_WINDOW").unwrap_or_else(|_| Uuid::new_v4().simple().to_string());
        let dir = Windows::new(&client).dir(&id)?;
        fs::create_dir_all(dir.join("inbox"))?;
        let lease = take_lease(&dir.join("owner.lock"), cancel)?
            .ok_or_else(|| eyre!("Window already registered"))?;
        let saved = if options.isolated {
            None
        } else {
            Some(
                try_acquire(&client.home.join("studio.lock"))?.ok_or_else(|| {
                    eyre!("This studio is already open. Use window list or gui --isolated")
                })?,
            )
        };
        let mut state = if options.isolated {
            Studio::default()
        } else {
            client.saved_studio()?
        };
        let resource = if options.demo {
            Resource::example(&client)?
        } else {
            options.resource
        };
        if resource != Resource::default() {
            studio::apply(&client, &mut state, Action::Open(resource), cancel)?;
        }
        if let Some(path) = options.output {
            studio::apply(&client, &mut state, Action::Folder(path), cancel)?;
        }
        let snapshot = studio::snapshot(&client, state, None, cancel)?;
        let window = Window {
            id,
            pid: process::id(),
            headless: options.headless,
            visible: !options.headless,
            geometry: options.geometry,
            state: snapshot,
            inspection: None,
            volume: None,
            comparison: None,
            error: None,
        };
        let frame = Frame {
            worker_busy: false,
            window,
            input: None,
            model: None,
            peer: None,
            maps: [None, None],
        };
        let mut this = Self {
            client,
            frame,
            dir,
            _lease: lease,
            saved,
            asset: None,
            peer: None,
            closing: false,
        };
        if let Err(error) = this.load(true, cancel) {
            this.frame.window.error = Some(format!("{error:#}"));
        }
        this.persist()?;
        Ok(this)
    }

    fn persist(&self) -> Result<()> {
        if self.saved.is_some() {
            replace(
                &self.client.home.join("studio.json"),
                &self.frame.window.state.studio,
            )?;
        }
        Ok(())
    }

    fn load(&mut self, replace_files: bool, cancel: &CancellationScope) -> Result<()> {
        let tab = self.frame.window.state.studio.current();
        if replace_files {
            self.frame.model = None;
            self.frame.peer = None;
            self.frame.window.comparison = None;
            self.peer = None;
            self.frame.maps = [None, None];
            self.frame.window.inspection = None;
            self.frame.window.volume = None;
            self.asset = None;
            self.frame.input = None;
            if let Some(path) = &tab.resource.image {
                let image = SourceImage::open(path, cancel)?;
                self.frame.input = Some(thumbnail(&DynamicImage::ImageRgba8(image.rgba), 512));
            }
            if tab.page == Page::Volume {
                let volume = if let Some(id) = &tab.resource.job {
                    self.frame
                        .window
                        .state
                        .displayed_grid()
                        .map(|v| v.verify(&self.client, id, cancel))
                        .transpose()?
                } else {
                    tab.resource
                        .volume
                        .as_deref()
                        .map(|p| preview::Volume::open(p, cancel))
                        .transpose()?
                };
                if let Some(grid) = volume {
                    self.frame.window.volume = Some(grid.receipt().clone());
                    self.asset = Some(grid.geometry);
                }
            } else if let Some(path) = &tab.resource.glb {
                let asset = if let Some(id) = &tab.resource.job {
                    let result = self.client.result(id)?;
                    let bytes = file_io::read(&self.client.retained_path(&result)?, cancel)?;
                    ensure!(
                        file_io::digest(&bytes, cancel)? == result.sha256,
                        "Stored revision failed its digest check"
                    );
                    Asset::decode(&bytes, cancel)?
                } else {
                    Asset::open(path, cancel)?
                };
                self.frame.window.inspection = Some(asset.inspect(cancel)?);
                self.frame.maps = asset
                    .maps()
                    .map(|img| Some(thumbnail(&DynamicImage::ImageRgb8(img.clone()), 768)));
                self.asset = Some(asset);
                if let Some(peer) = tab.displayed_comparison() {
                    self.peer = Some(peer.open(&self.client, cancel)?);
                }
            }
        }
        if let Some(asset) = &self.asset {
            let img = preview::render(asset, tab.camera, [768, 768], cancel)?;
            if let Some(peer) = &self.peer {
                let right = preview::render(peer, tab.camera, [768, 768], cancel)?;
                self.frame.window.comparison =
                    Some(preview::ViewComparison::measure(&img, &right, cancel)?);
                self.frame.peer = Some(texture(&right));
            }
            self.frame.model = Some(texture(&img));
        }
        Ok(())
    }
    fn edit(&mut self, action: Action, cancel: &CancellationScope) -> Result<()> {
        let mut next = self.frame.window.state.studio.clone();
        let force = matches!(action, Action::Refresh);
        let camera_only = matches!(action, Action::Camera(_));
        let notice = studio::apply(&self.client, &mut next, action, cancel)?;
        let state = if camera_only {
            let mut state = self.frame.window.state.clone();
            state.studio = next;
            state.notice = notice;
            state
        } else {
            studio::snapshot(&self.client, next, notice, cancel)?
        };
        self.present(state, force, cancel)
    }

    /// Keep the last good resource until both the preview and persisted
    /// selection are ready. A failed refresh will then retry the same result.
    fn present(&mut self, state: Snapshot, force: bool, cancel: &CancellationScope) -> Result<()> {
        let old = self.frame.window.state.studio.current();
        let current = state.studio.current();
        let other_changed = match (old.displayed_comparison(), current.displayed_comparison()) {
            (None, None) => false,
            (Some(a), Some(b)) => a.sha256 != b.sha256 || a.path != b.path || a.job != b.job,
            _ => true,
        };
        let replace_files = force
            || other_changed
            || old.resource != current.resource
            || (old.page == Page::Volume) != (current.page == Page::Volume)
            || self.frame.window.state.displayed_grid() != state.displayed_grid();
        let redraw = replace_files || old.camera != current.camera;
        let before = self.frame.clone();
        let previous = if replace_files {
            (self.asset.take(), self.peer.take())
        } else {
            (None, None)
        };
        self.frame.window.state = state;
        self.frame.window.error = None;
        let result = (|| -> Result<()> {
            if redraw {
                self.load(replace_files, cancel)?;
            }
            cancel.bail_if_cancelled()?;
            self.persist()
        })();
        if result.is_err() {
            self.frame = before;
            if replace_files {
                (self.asset, self.peer) = previous;
            }
        }
        result
    }

    fn refresh(&mut self, cancel: &CancellationScope) -> Result<bool> {
        let state = &self.frame.window.state;
        let next = studio::snapshot(
            &self.client,
            state.studio.clone(),
            state.notice.clone(),
            cancel,
        )?;
        if state.worker == next.worker
            && state.jobs == next.jobs
            && state.setup == next.setup
            && state.studio == next.studio
        {
            return Ok(false);
        }
        let changed = state.studio.current().resource != next.studio.current().resource
            || state.displayed_grid() != next.displayed_grid();
        if changed {
            self.present(next, true, cancel)?;
        } else {
            self.frame.window.state = next;
        }
        Ok(true)
    }

    fn publish(&self, ctx: &Context, tx: &Sender<Effect>) -> Result<()> {
        replace(&self.dir.join("window.json"), &self.frame.window)?;
        tx.send(Effect::Update(Box::new(self.frame.clone())))
            .map_err(|error| eyre!("Window closed: {error}"))?;
        ctx.request_repaint();
        Ok(())
    }
    fn screenshot(
        &self,
        path: &Path,
        tx: &Sender<Effect>,
        ctx: &Context,
        cancel: &CancellationScope,
    ) -> Result<()> {
        ensure!(
            self.frame.window.headless || self.frame.window.visible,
            "Show this window before capturing its frame"
        );
        let (reply, rx) = mpsc::sync_channel(1);
        tx.send(Effect::Capture(reply))
            .map_err(|error| eyre!("Window closed: {error}"))?;
        ctx.request_repaint();
        let start = Instant::now();
        let image = loop {
            cancel.bail_if_cancelled()?;
            match rx.recv_timeout(Duration::from_millis(150)) {
                Ok(image) => break image,
                Err(RecvTimeoutError::Timeout) if start.elapsed() < Duration::from_secs(20) => {}
                _ => {
                    eyre::bail!("Window did not supply a frame");
                }
            }
        };
        let [w, h] = image.size;
        let rgba = super::raster::convert_alpha(&image.pixels).map_or_else(
            || {
                image
                    .pixels
                    .iter()
                    .flat_map(Color32::to_array)
                    .collect::<Vec<_>>()
            },
            Vec::into_flattened,
        );
        let buffer = RgbaImage::from_raw(w.try_into()?, h.try_into()?, rgba)
            .ok_or_else(|| eyre!("Invalid screenshot"))?;
        file_io::write_new(path, &encode_png(&buffer)?, cancel)?;
        Ok(())
    }
    fn dispatch(
        &mut self,
        command: Operation,
        png: &Path,
        tx: &Sender<Effect>,
        ctx: &Context,
        cancel: &CancellationScope,
    ) -> Result<()> {
        match command {
            Operation::Edit(action) => self.edit(action, cancel)?,
            Operation::Snapshot => {
                self.refresh(cancel)?;
            }
            Operation::Resize(size) => {
                size.validate()?;
                ensure!(
                    self.frame.window.headless
                        || (size.scale - self.frame.window.geometry.scale).abs() < f32::EPSILON,
                    "Native scale follows display DPI"
                );
                self.frame.window.geometry = size;
                tx.send(Effect::Resize(size))
                    .map_err(|error| eyre!("Window closed: {error}"))?;
            }
            Operation::Capture => self.screenshot(png, tx, ctx, cancel)?,
            Operation::Close => self.closing = true,
            Operation::Show | Operation::Hide => {
                ensure!(
                    !self.frame.window.headless,
                    "A headless session has no native window to show or hide"
                );
                let visible = matches!(command, Operation::Show);
                self.frame.window.visible = visible;
                tx.send(Effect::Visibility(visible))
                    .map_err(|error| eyre!("Window closed: {error}"))?;
            }
        }
        Ok(())
    }

    fn local_command(
        &mut self,
        command: Command,
        pending: &mut Option<WorkerChange>,
        cancel: &CancellationScope,
    ) -> Result<()> {
        cancel.bail_if_cancelled()?;
        match command {
            Command::Edit(Action::Admission) => {
                ensure!(pending.is_none(), "A setup operation is in progress");
                let client = self.client.clone();
                let settings = self.frame.window.state.studio.current().settings;
                *pending = Some(WorkerChange::start(cancel, move |scope| {
                    studio::gpu_message(&client, settings, scope)
                })?);
                self.frame.window.error = None;
            }
            Command::Edit(action @ (Action::Start(_) | Action::Stop)) => {
                ensure!(pending.is_none(), "A worker change is in progress");
                let start = if let Action::Start(backend) = action {
                    Some(backend)
                } else {
                    None
                };
                let client = self.client.clone();
                *pending = Some(WorkerChange::start(cancel, move |scope| {
                    studio::change_worker(&client, start, scope).map(str::to_owned)
                })?);
                self.frame.window.error = None;
            }
            Command::Edit(action) => self.edit(action, cancel)?,
            Command::Pick(picker) => {
                ensure!(
                    !self.frame.window.headless,
                    "Provide an explicit file path for a headless session"
                );
                if let Some(action) = picker.select() {
                    self.edit(action, cancel)?;
                }
            }
            Command::Size(size) => self.frame.window.geometry = size,
            Command::Exit => self.closing = true,
        }
        Ok(())
    }

    fn worker_ready(&mut self, message: String, cancel: &CancellationScope) -> Result<()> {
        // The active resource may have changed while waiting. Advance the live
        // session in place, never restore a snapshot from the start of Setup.
        self.frame.window.state.studio.advance()?;
        self.frame.window.state.notice = Some(message);
        self.frame.window.error = None;
        self.persist()?;
        self.refresh(cancel)?;
        Ok(())
    }

    pub(super) fn run(
        &mut self,
        ctx: &Context,
        rx: &Receiver<Command>,
        tx: &Sender<Effect>,
        cancel: &CancellationScope,
    ) -> Result<()> {
        self.publish(ctx, tx)?;
        let mut checked = Instant::now();
        let dir = self.dir.clone();
        let mut pending: Option<WorkerChange> = None;
        while !self.closing && !cancel.is_cancelled() && !dir.join("abandon").try_exists()? {
            let mut changed = false;
            let mut finished = false;
            if let Some(outcome) = pending.as_mut().and_then(WorkerChange::poll) {
                pending = None;
                if let Err(error) = outcome.and_then(|message| self.worker_ready(message, cancel)) {
                    self.frame.window.error = Some(format!("{error:#}"));
                }
                finished = true;
                changed = true;
            }
            match rx.recv_timeout(Duration::from_millis(80)) {
                Ok(Command::Exit) | Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {}
                Ok(cmd) => {
                    if cancel.is_cancelled() {
                        break;
                    }
                    let lifecycle = matches!(
                        &cmd,
                        Command::Edit(Action::Start(_) | Action::Stop | Action::Admission)
                    );
                    let result = self.local_command(cmd, &mut pending, cancel);
                    if lifecycle {
                        finished = pending.is_none();
                    }
                    if let Err(error) = result {
                        self.frame.window.error = Some(format!("{error:#}"));
                    }
                    changed = true;
                }
            }
            if self.closing || cancel.is_cancelled() {
                break;
            }
            if checked.elapsed()
                >= Duration::from_millis(if self.frame.window.state.worker.running {
                    550
                } else {
                    2100
                })
            {
                match self.refresh(cancel) {
                    Ok(update) => changed |= update,
                    Err(error) => {
                        self.frame.window.error = Some(format!("{error:#}"));
                        changed = true;
                    }
                }
                checked = Instant::now();
            }
            if cancel.is_cancelled() {
                break;
            }
            if changed {
                self.publish(ctx, tx)?;
            }
            if finished {
                drop(tx.send(Effect::WorkerCommandFinished));
                ctx.request_repaint();
            }
            window::respond(&dir, |request, png| {
                cancel.bail_if_cancelled()?;
                ensure!(!self.closing, "Window closing");
                ensure!(
                    request
                        .revision
                        .is_none_or(|r| r == self.frame.window.state.studio.revision),
                    "Stale session revision"
                );
                ensure!(
                    pending.is_none()
                        || !matches!(
                            &request.operation,
                            Operation::Edit(Action::Start(_) | Action::Stop | Action::Admission)
                        ),
                    "A worker change is in progress"
                );
                let result = self.dispatch(request.operation, png, tx, ctx, cancel);
                if let Err(error) = &result {
                    self.frame.window.error = Some(format!("{error:#}"));
                }
                self.publish(ctx, tx)?;
                result.wrap_err("Window action failed")?;
                Ok(self.frame.window.clone())
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::Geometry;
    use teamy_cancellation::CancellationToken;

    fn fixture(cancel: &CancellationScope) -> Result<(Owner, tempfile::TempDir)> {
        let root = tempfile::tempdir()?;
        let client = Client::at(root.path())?;
        let state = studio::snapshot(&client, Studio::default(), None, cancel)?;
        let window = Window {
            id: Uuid::new_v4().simple().to_string(),
            pid: process::id(),
            headless: true,
            visible: false,
            geometry: Geometry::default(),
            state,
            inspection: None,
            volume: None,
            comparison: None,
            error: None,
        };
        let frame = Frame {
            window,
            worker_busy: false,
            input: Some(texture(&RgbaImage::new(2, 2))),
            model: None,
            peer: None,
            maps: [None, None],
        };
        let dir = Windows::new(&client).dir(&frame.window.id)?;
        fs::create_dir_all(dir.join("inbox"))?;
        let lease =
            take_lease(&dir.join("owner.lock"), cancel)?.ok_or_else(|| eyre!("Test lease busy"))?;
        let owner = Owner {
            frame,
            client,
            dir,
            _lease: lease,
            saved: Some(File::create_new(root.path().join("saved.lock"))?),
            asset: None,
            peer: None,
            closing: false,
        };
        owner.persist()?;
        Ok((owner, root))
    }

    #[test]
    fn grid_updates_only_for_the_selected_job_and_does_not_replace_a_good_view_on_error()
    -> Result<()> {
        use crate::sdk::JobId;
        use crate::sdk::JobSnapshot;
        use crate::sdk::JobSpec;
        use crate::sdk::JobState;
        use crate::sdk::JobVolume;
        use crate::sdk::Settings;
        use crate::sdk::Task;

        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let (mut owner, _root) = fixture(&scope)?;
            let id = JobId::new();
            let dir = owner.client.job_dir(&id)?;
            fs::create_dir_all(&dir)?;
            let spec = JobSpec {
                task: Task::GenerateMesh,
                settings: Settings::default(),
                input_sha256: String::new(),
                output: None,
                created_utc_ms: 0,
                generation: JobId::new().to_string(),
                recovery_id: None,
            };
            let mut job = JobSnapshot::new(id.clone(), &spec, 0);
            job.transition(JobState::Cancelled, "Synthetic snapshot fixture", None);
            owner.client.save(&job)?;
            let mut next = owner.frame.window.state.clone();
            next.studio.tab().resource.job = Some(id.clone());
            next.studio.tab().navigate(Page::Volume);
            owner.present(next, false, &scope)?;
            assert!(owner.frame.window.volume.is_none());
            for side in [32_u8, 64] {
                let mut mask = vec![0; usize::from(side).pow(3)];
                mask[5] = 1;
                let scratch = dir.join(format!("occupancy-{side}.u8"));
                fs::write(&scratch, mask)?;
                job.volume = Some(JobVolume::read(&scratch, &scope)?.0);
                owner.client.save(&job)?;
                assert!(owner.refresh(&scope)?);
                assert_eq!(owner.frame.window.volume, job.volume);
                assert_eq!(owner.client.volume(&id, &scope)?.receipt().side, side);
                assert!(owner.frame.window.inspection.is_none());
                assert!(owner.frame.maps.iter().all(Option::is_none));
            }
            let image = Arc::clone(owner.frame.model.as_ref().expect("Grid was rendered"));
            let mut changed = vec![0; 64 * 64 * 64];
            changed[6] = 1;
            fs::write(dir.join("occupancy-64.u8"), changed)?;
            let _ = owner
                .client
                .volume(&id, &scope)
                .expect_err("Different grid with identical count");
            let _ = owner
                .edit(Action::Refresh, &scope)
                .expect_err("Detected changed mask");
            assert!(
                owner
                    .frame
                    .model
                    .as_ref()
                    .is_some_and(|v| Arc::ptr_eq(v, &image))
            );
            owner.edit(Action::Navigate(Page::Viewport), &scope)?;
            assert!(owner.frame.window.volume.is_none());
            assert!(owner.frame.model.is_none());
            Ok(())
        })
    }

    #[test]
    fn native_commands_are_handled_without_painting_a_hidden_window() -> Result<()> {
        use super::super::StudioApp;
        use crate::window::Request;
        use eframe::App;
        use eframe::Frame as NativeFrame;
        use eframe::egui::RawInput;
        use eframe::egui::ViewportCommand;
        use eframe::egui::ViewportId;
        use eframe::egui::vec2;
        use std::thread;
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let (mut owner, root) = fixture(&scope)?;
            owner.frame.window.headless = false;
            let id = owner.frame.window.id.clone();
            let windows = Windows::new(&owner.client);
            let ctx = Context::default();
            let mut app = StudioApp::new(&ctx, owner, &scope);
            let mut frame = NativeFrame::_new_kittest();
            let request = |operation| {
                windows.send(
                    &Request {
                        window: id.clone(),
                        revision: None,
                        operation,
                    },
                    None,
                    &scope,
                )
            };
            let mut logic = |expected: ViewportCommand| {
                let start = Instant::now();
                loop {
                    let output =
                        ctx.run_logic(&RawInput::default(), |ctx| app.logic(ctx, &mut frame));
                    if output
                        .viewport_commands
                        .get(&ViewportId::ROOT)
                        .is_some_and(|cmds| cmds.contains(&expected))
                    {
                        break;
                    }
                    assert!(
                        start.elapsed() < Duration::from_secs(3),
                        "Missing {expected:?} in hidden logic pass"
                    );
                    thread::sleep(Duration::from_millis(5));
                }
            };
            assert!(request(Operation::Show)?.visible);
            logic(ViewportCommand::Visible(true));
            let size = Geometry {
                width: 960,
                height: 640,
                scale: 1.,
            };
            assert_eq!(request(Operation::Resize(size))?.geometry, size);
            logic(ViewportCommand::InnerSize(vec2(960., 640.)));
            assert!(!request(Operation::Hide)?.visible);
            logic(ViewportCommand::Visible(false));
            request(Operation::Close)?;
            logic(ViewportCommand::Close);
            drop(app);
            root.close()?;
            Ok(())
        })
    }

    #[test]
    fn load_failure_preserves_saved_and_visible_selection() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let (mut owner, root) = fixture(&scope)?;
            let before = owner.frame.window.state.studio.clone();
            let image = Arc::clone(
                owner
                    .frame
                    .input
                    .as_ref()
                    .ok_or_else(|| eyre!("Missing fixture"))?,
            );
            let mut next = owner.frame.window.state.clone();
            next.studio.advance()?;
            next.studio.tabs[0].resource.glb = Some(root.path().join("missing.glb"));
            assert!(owner.present(next, false, &scope).is_err());
            assert_eq!(owner.frame.window.state.studio, before);
            assert_eq!(owner.client.saved_studio()?, before);
            assert!(
                owner
                    .frame
                    .input
                    .as_ref()
                    .is_some_and(|current| Arc::ptr_eq(current, &image))
            );
            let mut next = owner.frame.window.state.clone();
            next.studio.advance()?;
            owner.present(next, false, &scope)?;
            assert_eq!(owner.client.saved_studio()?.revision, before.revision + 1);
            drop(owner);
            root.close()?;
            Ok(())
        })
    }
}
