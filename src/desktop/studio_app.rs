use super::Owner;
use super::command::Command;
use super::effect::Effect;
use super::frame::Frame;
use super::images::Images;
use super::theme;
use super::views;
use crate::preview::Camera;
use crate::studio::Action;
use crate::window::Geometry;
use eframe::egui::ColorImage;
use eframe::egui::Context;
use eframe::egui::Event;
use eframe::egui::Ui;
use eframe::egui::UserData;
use eframe::egui::ViewportCommand;
use eframe::egui::{self};
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::SyncSender;
use std::sync::mpsc::TrySendError;
use std::sync::mpsc::{self};
use std::thread;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;

/// Rendering only consumes ready images. The owner serializes all side effects and captures.
pub(super) struct StudioApp {
    frame: Frame,
    images: Images,
    rx: Receiver<Effect>,
    tx: SyncSender<Command>,
    capture: Option<SyncSender<Arc<ColorImage>>>,
    settle: u8,
    thread: Option<thread::JoinHandle<()>>,
    pub next_geometry: Option<Geometry>,
    observed_geometry: Geometry,
    camera: Camera,
    pending_view: Option<Camera>,
    awaiting_view: bool,
    issue: Option<String>,
    owner_stop: CancellationToken,
}

impl StudioApp {
    pub(super) fn new(ctx: &Context, mut owner: Owner, cancel: &CancellationScope) -> Self {
        theme::configure(ctx);
        let frame = owner.frame.clone();
        let camera = frame.window.state.studio.current().camera;
        let mut images = Images::default();
        images.sync(ctx, None, &frame);
        let (tx, commands) = mpsc::sync_channel(16);
        let (updates, rx) = mpsc::channel();
        let parent = cancel.clone();
        let owner_stop = CancellationToken::new();
        let signal = owner_stop.clone();
        let context = ctx.clone();
        let thread = thread::spawn(move || {
            let child = signal.clone();
            let _link = parent.register_listener(move |reason| child.request_cancel(reason));
            if parent.is_cancelled() {
                signal.request_cancel("Closing studio");
            }
            if let Err(error) =
                signal.with_scope(|scope| owner.run(&context, &commands, &updates, &scope))
            {
                tracing::error!(%error,"Mesh window owner failed");
                drop(updates.send(Effect::Failed(format!("{error:#}"))));
            }
            drop(updates.send(Effect::Close));
            context.request_repaint();
        });
        Self {
            observed_geometry: frame.window.geometry,
            frame,
            images,
            tx,
            rx,
            capture: None,
            settle: 0,
            thread: Some(thread),
            next_geometry: None,
            camera,
            pending_view: None,
            awaiting_view: false,
            issue: None,
            owner_stop,
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Logical dimensions are validated to fit the bounded viewport"
    )]
    fn update(&mut self, ctx: &Context) {
        while let Ok(effect) = self.rx.try_recv() {
            match effect {
                Effect::Update(frame) => {
                    let previous = self.frame.window.state.studio.current();
                    let tab = frame.window.state.studio.current();
                    if tab.id != previous.id
                        || tab.camera != previous.camera
                        || frame.window.error.is_some()
                    {
                        self.awaiting_view = false;
                        if self.pending_view.is_none() || tab.id != previous.id {
                            self.camera = tab.camera;
                        }
                        if tab.id != previous.id {
                            self.pending_view = None;
                        }
                    }
                    self.images.sync(ctx, Some(&self.frame), &frame);
                    let busy = self.frame.worker_busy;
                    self.frame = *frame;
                    self.frame.worker_busy = busy;
                    self.issue = None;
                }
                Effect::Capture(reply) => {
                    self.capture = Some(reply);
                    self.settle = 2;
                    ctx.request_repaint();
                }
                Effect::WorkerCommandFinished => self.frame.worker_busy = false,
                Effect::Close => ctx.send_viewport_cmd(ViewportCommand::Close),
                Effect::Failed(error) => self.issue = Some(error),
                Effect::Resize(size) => {
                    if self.frame.window.headless {
                        self.next_geometry = Some(size);
                    } else {
                        ctx.send_viewport_cmd(ViewportCommand::InnerSize(egui::vec2(
                            size.width as f32,
                            size.height as f32,
                        )));
                    }
                    ctx.request_repaint();
                }
                Effect::Visibility(visible) => {
                    ctx.send_viewport_cmd(ViewportCommand::Visible(visible));
                    if visible {
                        ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
                    }
                }
            }
        }
    }
    fn receive_screenshot(&mut self, ctx: &Context) {
        // Hidden logic passes retain the last visible input. Only consume
        // events after issuing this capture's own viewport request.
        if self.capture.is_some() && self.settle == 0 {
            let viewport = ctx.viewport_id();
            let image = ctx.input(|input| {
                input.events.iter().find_map(|e| match e {
                    Event::Screenshot {
                        image, viewport_id, ..
                    } if *viewport_id == viewport => Some(Arc::clone(image)),
                    _ => None,
                })
            });
            if let Some(image) = image
                && let Some(reply) = self.capture.take()
            {
                drop(reply.send(image));
            }
        }
    }
    #[expect(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "Native content rect has finite positive logical dimensions"
    )]
    pub(super) fn draw(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        if self.frame.window.headless {
            self.update(&ctx);
        }
        self.receive_screenshot(&ctx);
        if !self.frame.window.headless {
            let rect = ui.max_rect();
            let size = Geometry {
                width: rect.width().round() as u32,
                height: rect.height().round() as u32,
                scale: ctx.pixels_per_point(),
            };
            // Effect::Resize is a request. The old OS client rect can remain
            // visible for a frame. Never send it back as a new observation.
            if self.observed_geometry != size && size.validate().is_ok() {
                if let Err(error) = self.tx.try_send(Command::Size(size)) {
                    self.issue = Some(error.to_string());
                    ctx.request_repaint();
                } else {
                    self.observed_geometry = size;
                    self.frame.window.geometry = size;
                }
            }
        }
        let commands = views::draw(
            ui,
            &self.frame,
            &self.images,
            self.camera,
            self.issue.as_deref(),
        );
        for action in commands {
            if let Command::Edit(Action::Camera(camera)) = action {
                self.pending_view = Some(camera);
                self.camera = camera;
            } else {
                let lifecycle = matches!(
                    &action,
                    Command::Edit(Action::Start(_) | Action::Stop | Action::Admission)
                );
                if lifecycle && self.frame.worker_busy {
                    continue;
                }
                if let Err(error) = self.tx.try_send(action) {
                    self.issue = Some(format!("Window busy: {error}"));
                } else if lifecycle {
                    self.frame.worker_busy = true;
                }
            }
        }
        if !self.awaiting_view
            && let Some(camera) = self.pending_view.take()
            && camera != self.frame.window.state.studio.current().camera
        {
            match self.tx.try_send(Command::Edit(Action::Camera(camera))) {
                Ok(()) => self.awaiting_view = true,
                Err(TrySendError::Full(_)) => {
                    self.pending_view = Some(camera);
                    ctx.request_repaint();
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.issue = Some("Window owner stopped".into());
                }
            }
        }
        if self.capture.is_some() {
            if self.settle == 1 {
                ctx.send_viewport_cmd(ViewportCommand::Screenshot(UserData::default()));
            }
            if self.settle > 0 {
                self.settle -= 1;
                ctx.request_repaint();
            }
        }
    }
}

impl eframe::App for StudioApp {
    fn logic(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        // A hidden eframe window skips ui() but still runs logic() after
        // request_repaint. Visibility and close must remain responsive there.
        self.update(ctx);
    }
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
    }
}
impl Drop for StudioApp {
    fn drop(&mut self) {
        self.capture.take();
        self.owner_stop.request_cancel("Studio window closing");
        drop(self.tx.try_send(Command::Exit));
        if let Some(handle) = self.thread.take()
            && handle.join().is_err()
        {
            tracing::error!("Window owner panicked");
        }
    }
}
