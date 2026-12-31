use super::command::Command;
use super::frame::Frame;
use super::images::Images;
use super::picker::Picker;
use super::theme::ERR;
use super::theme::MINT;
use super::theme::MUTED;
use super::theme::PANEL;
use super::theme::TEXT;
use super::theme::WARN;
use super::theme::button;
use super::theme::caption;
use super::theme::count;
use super::theme::fit;
use super::theme::muted;
use super::theme::primary;
use super::theme::short;
use super::views::area;
use crate::asset::ExportPart;
use crate::asset::Inspection;
use crate::asset::OverlapCounts;
use crate::asset::OverlapReport;
use crate::model::kandinsky::Component;
use crate::sdk::Backend;
use crate::sdk::JobSnapshot;
use crate::sdk::JobState;
use crate::sdk::ModelProfile;
use crate::sdk::Progress;
use crate::sdk::Task;
use crate::sdk::WorkerStatus;
use crate::studio::Action;
use crate::studio::ConfigChange;
use crate::studio::Page;
use crate::studio::Setup;
use crate::studio::Snapshot;
use eframe::egui::Grid;
use eframe::egui::Rect;
use eframe::egui::RichText;
use eframe::egui::ScrollArea;
use eframe::egui::Ui;
use eframe::egui::Vec2;
use eframe::egui::{self};

pub(super) fn workspace(ui: &mut Ui, r: Rect, frame: &Frame, out: &mut Vec<Command>) {
    let mut page = area(ui, "main-page", r.shrink2(Vec2::new(20., 16.)), false);
    let state = &frame.window.state;
    let jobs = state.studio.current().page == Page::Jobs;
    let settings = state.studio.current().settings;
    let kandinsky = settings.profile == ModelProfile::Kandinsky3d;
    ScrollArea::vertical()
        .id_salt(if jobs { "job-list" } else { "settings-page" })
        .auto_shrink([false, false])
        .show(&mut page, |ui| {
            ui.set_max_width(ui.available_width().min(if jobs { 870. } else { 1260. }));
            ui.horizontal_wrapped(|ui| {
                ui.heading(if jobs {
                    "Jobs & revisions"
                } else {
                    "Model setup"
                });
                if button(ui, "Refresh", false).clicked() {
                    out.push(Command::Edit(Action::Refresh));
                }
                if !jobs
                    && ui
                        .add_enabled(!frame.worker_busy, egui::Button::new("Check GPU"))
                        .clicked()
                {
                    out.push(Command::Edit(Action::Admission));
                }
            });
            ui.add_space(8.);
            if jobs {
                revisions(ui, state, out);
            } else if let Some(setup) = &state.setup {
                if let Some(notice) = &state.notice {
                    ui.label(RichText::new(notice).color(TEXT));
                    ui.add_space(8.);
                }
                ui.horizontal_wrapped(|ui| {
                    for profile in ModelProfile::ALL {
                        if button(ui, profile.title(), settings.profile == profile).clicked()
                            && settings.profile != profile
                        {
                            let mut next = settings;
                            next.profile = profile;
                            out.push(Command::Edit(Action::Settings(next)));
                        }
                    }
                });
                ui.add_space(12.);
                if kandinsky {
                    kandinsky_setup(ui, frame, setup, out);
                } else if ui.available_width() >= 1020. {
                    ui.columns(2, |columns| {
                        let left = &mut columns[0];
                        left.set_max_width((left.available_width() - 10.).max(1.));
                        worker_panel(left, frame, setup, out);
                        egui::Frame::new()
                            .fill(PANEL)
                            .inner_margin(16)
                            .corner_radius(10)
                            .show(&mut columns[1], |ui| {
                                ui.set_min_width(ui.available_width());
                                files_panel(ui, frame, setup, out);
                            });
                    });
                } else {
                    worker_panel(ui, frame, setup, out);
                    ui.add_space(12.);
                    ui.separator();
                    ui.add_space(6.);
                    files_panel(ui, frame, setup, out);
                }
            }
        });
}

fn kandinsky_worker(ui: &mut Ui, frame: &Frame, setup: &Setup, out: &mut Vec<Command>) {
    use crate::model::kandinsky::Inventory;
    let worker = &frame.window.state.worker;
    let textured = frame
        .window
        .state
        .studio
        .current()
        .settings
        .kandinsky
        .textured();
    let ready = Inventory::required(&setup.inventory, textured).is_ok();
    let wide = ui.available_width() >= 555.;
    let summary = if textured {
        "Native CUDA · 50 coarse, 30 detail and 20 texture steps"
    } else {
        "Native CUDA · geometry only · 50 coarse and 30 detail steps"
    };
    ui.horizontal_wrapped(|ui| {
        if worker.running {
            ui.colored_label(
                MINT,
                format!(
                    "{}   ·   capacity {}",
                    worker.backend.name(),
                    worker.capacity
                ),
            );
            if ui
                .add_enabled(
                    !worker.stopping && !frame.worker_busy,
                    egui::Button::new("Stop worker"),
                )
                .clicked()
            {
                out.push(Command::Edit(Action::Stop));
            }
            if worker.backend != Backend::NativeKandinsky {
                ui.label(muted("Stop the current worker to switch to Kandinsky3D."));
            } else if button(ui, "Studio", false).clicked() {
                out.push(Command::Edit(Action::Navigate(Page::Viewport)));
            }
        } else {
            if super::theme::primary(
                ui,
                "Start worker",
                152.,
                ready
                    && !frame.worker_busy
                    && setup.native_issue.is_none()
                    && setup.gpu_issue.is_none(),
            )
            .on_hover_text("worker start --backend native-kandinsky")
            .clicked()
            {
                out.push(Command::Edit(Action::Start(Backend::NativeKandinsky)));
            }
            if wide {
                ui.label(muted(summary));
            }
        }
    });
    if !wide && !worker.running {
        ui.label(muted(summary));
    }
    if let Some(issue) = setup.native_issue.as_ref().or(setup.gpu_issue.as_ref()) {
        ui.colored_label(WARN, issue);
    }
    if let Some(issue) = worker.reason.as_deref().filter(|s| *s != "Worker stopped") {
        ui.colored_label(WARN, issue);
    }
}

fn texture_cache(ui: &mut Ui, frame: &Frame, setup: &Setup, out: &mut Vec<Command>) {
    use crate::sdk::TextureCache;
    let selected = setup.config.texture_cache;
    ui.add_space(8.);
    caption(ui, "TEXTURE MEMORY");
    ui.add_enabled_ui(
        !frame.window.state.worker.running && !frame.worker_busy,
        |ui| {
            ui.horizontal_wrapped(|ui| {
                for (policy, label) in [
                    (TextureCache::Auto, "Auto"),
                    (TextureCache::Stream, "Stream"),
                ] {
                    let active = selected == policy;
                    if button(ui, label, active).clicked() && !active {
                        out.push(Command::Edit(Action::Configure(
                            ConfigChange::TextureCache(policy),
                        )));
                    }
                }
            });
        },
    );
    ui.label(muted(match selected {
        TextureCache::Auto => "Reuse weights in up to 4.25 GiB of spare RAM during texture sampling. Release them under memory pressure.",
        TextureCache::Stream => "Read deferred weights from disk every step. Uses less RAM and may take longer.",
    }));
}

fn kandinsky_setup(ui: &mut Ui, frame: &Frame, setup: &Setup, out: &mut Vec<Command>) {
    let state = &frame.window.state;
    kandinsky_worker(ui, frame, setup, out);
    ui.add_space(8.);
    caption(ui, "LOCAL MODEL FILES");
    if let Ok(path) = setup.config.kandinsky_path() {
        short(ui, &path.display().to_string());
    }
    if let Some(issue) = &setup.weight_issue {
        ui.colored_label(WARN, issue);
    }
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                !state.worker.running && !frame.worker_busy,
                egui::Button::new("Choose cache folder"),
            )
            .clicked()
        {
            out.push(Command::Pick(Picker::KandinskyRoot));
        }
        if button(ui, "Check sizes", false).clicked() {
            out.push(Command::Edit(Action::Configure(ConfigChange::Validate)));
        }
    });
    if state.worker.running {
        ui.label(muted(
            "Stop the worker before changing model paths or memory settings.",
        ));
    }
    ui.add_space(6.);
    let textured = state.studio.current().settings.kandinsky.textured();
    for inventory in &setup.inventory {
        let optional = !textured && inventory.component == Component::Texture;
        let ready = inventory.issues.is_empty();
        egui::Frame::new()
            .fill(PANEL)
            .inner_margin(8)
            .corner_radius(8)
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.strong(inventory.component.title());
                    ui.colored_label(
                        if ready {
                            MINT
                        } else if optional {
                            MUTED
                        } else {
                            WARN
                        },
                        format!("{} / {} files", inventory.files, inventory.expected_files),
                    );
                    let centi_gb = (inventory.bytes + 5_000_000) / 10_000_000;
                    ui.label(muted(format!(
                        "{}.{:02} GB",
                        centi_gb / 100,
                        centi_gb % 100
                    )));
                    if ready && ui.available_width() > 110. {
                        ui.label(muted("Sizes match"));
                    }
                });
                if optional && !ready {
                    ui.label(muted("Optional for geometry only"));
                } else if let Some(reason) = inventory.issues.first() {
                    ui.label(muted(reason));
                }
            });
    }
    ui.add_space(8.);
    ui.label(muted(
        "Choose Geometry only or Textured in Studio. Both require the licensed DINOv3 encoder and geometry files. Textured also requires the six-view weights.",
    ));
    if textured {
        texture_cache(ui, frame, setup, out);
    }
    if let Some(path) = &setup.jobs_path {
        ui.add_space(12.);
        caption(ui, "LOCAL JOB HISTORY");
        short(ui, &path.display().to_string());
        ui.label(muted("Mesh keeps each source, GLB and recovery checkpoints here. Choosing an output folder saves another copy of the GLB."));
        ui.label(muted("Checkpoints can take several GiB. They stay available for retries until you remove them."));
    }
}

fn worker_panel(ui: &mut Ui, frame: &Frame, setup: &Setup, out: &mut Vec<Command>) {
    ui.add_enabled_ui(!frame.worker_busy, |ui| {
        worker(ui, &frame.window.state, setup, out);
    });
    if frame.worker_busy {
        ui.label(muted("Checking setup…"));
    }
}

fn files_panel(ui: &mut Ui, frame: &Frame, setup: &Setup, out: &mut Vec<Command>) {
    let running = frame.window.state.worker.running;
    ui.add_enabled_ui(!running && !frame.worker_busy, |ui| {
        configuration(ui, setup, out);
    });
    if running {
        ui.label(muted(
            "Stop the worker before changing files or connection.",
        ));
    }
    ui.add_space(12.);
    caption(ui, "INPUT & OUTPUT");
    ui.label("Choose a transparent RGBA PNG, 2 to 4,096 pixels per side. Use Cutout for a solid background.");
    ui.label(muted("Each export has its own revision folder. A flagged GLB is named review.glb. Preview, inspection and export work without model weights."));
}

fn revisions(ui: &mut Ui, state: &Snapshot, out: &mut Vec<Command>) {
    if state.jobs.is_empty() {
        ui.label(muted(
            "No jobs yet. Open an image in Studio to start a revision.",
        ));
    }
    for job in &state.jobs {
        ui.push_id(job.id.to_string(), |ui| {
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                if button(ui, &format!("#{}", &job.id.to_string()[..8]), false).clicked() {
                    out.push(Command::Edit(Action::Job(job.id.clone())));
                }
                ui.label(RichText::new(&job.model).strong());
                if let Some(backend) = job.backend {
                    ui.label(muted(backend.name()));
                }
                let color = match job.state {
                    JobState::Succeeded => MINT,
                    JobState::Failed => ERR,
                    JobState::Partial => WARN,
                    _ => MUTED,
                };
                ui.label(RichText::new(job.state.name()).color(color));
                ui.label(muted(super::job_progress::elapsed(job.elapsed_ms)));
                revision_controls(ui, job, &state.worker, out);
            });
            let mut summary = job.progress.clone();
            // The whole-job byte average describes a completed input. Never
            // present it as a live transfer speed during sampling or export.
            if summary.bytes_total == Some(summary.bytes_done) {
                summary.bytes_per_second = None;
            }
            ui.label(muted(format!("{}    ·    {}", job.stage, summary.label())));
            if let Some(stage) = &job.stage_progress {
                ui.label(muted(stage.label()));
            }
            gpu_history(ui,job);
            if let Some(step)=job.progress.kandinsky_checkpoint{
                ui.label(muted(step.label())).on_hover_text("On retry, Mesh verifies the saved state, source, seed and stage inputs.");
            }
            if let Some(step) = job.last_checkpoint {
                ui.label(muted(step.label())).on_hover_text(
                    "A native retry checks the device, saved steps and their inputs before resuming.",
                );
            }
            if let Some(result) = &job.result {
                ui.horizontal_wrapped(|ui| {
                    ui.label(format!("{} triangles", count(result.inspection.triangles)));
                    #[expect(clippy::cast_precision_loss,reason="Human-sized display. Exact GLB bytes remain in inspection")]
                    let size=Progress::size(result.inspection.bytes as f64);
                    ui.label(muted(format!("GLB   {size}")));
                    if result.review.is_empty() {
                        ui.colored_label(MINT, "Topology clear");
                    } else {
                        ui.colored_label(WARN, format!("{} review flags", result.review.len()));
                    }
                    if let Some(cleanup) = result.postprocess
                        && (cleanup.removed_triangles > 0 || cleanup.smoothing_pairs > 0)
                    {
                        ui.label(muted(format!(
                            "Trimmed {} faces   ·   {} smoothing pairs",
                            cleanup.removed_triangles, cleanup.smoothing_pairs
                        )));
                    }
                    if let Some(uv)=result.postprocess.and_then(|p|p.uv){
                        ui.label(muted(format!("PEC   ·   {} charts   ·   {} conformal   ·   {} splits",uv.projected+uv.conformal,uv.conformal,uv.splits)))
                            .on_hover_text(format!("{} projected texels and {} filled texels across {} original regions",uv.covered_texels,uv.filled_texels,uv.regions));
                    }
                    if let Some(origin) = &job.geometry_source {
                        ui.label(muted(format!("Shape from #{}", origin.short_id()))).on_hover_text(&origin.sha256);
                    } else if result.reused_surface == Some(true) {
                        ui.label(muted("Reused reduced surface and source index"));
                    } else if result.reused_index == Some(true) {
                        ui.label(muted("Reused geometry, materials and index"));
                    } else if result.reused_decode == Some(true) {
                        ui.label(muted(if job.settings.profile==ModelProfile::Kandinsky3d{"Restored detail surface"}else{"Reused geometry and materials"}));
                    } else if let Some(warm) = result.warm {
                        ui.label(muted(if warm { "Warm model" } else { "Cold load" }));
                    }
                });
                short(ui, &result.path.display().to_string());
            }
            if let Some(error) = &job.error {
                ui.colored_label(ERR, &error.message);
            }
        });
    }
}

fn revision_controls(
    ui: &mut Ui,
    job: &JobSnapshot,
    worker: &WorkerStatus,
    out: &mut Vec<Command>,
) {
    if !job.state.terminal() {
        if ui
            .add_enabled(
                job.state != JobState::Cancelling,
                egui::Button::new("Cancel"),
            )
            .clicked()
        {
            out.push(Command::Edit(Action::Cancel(job.id.clone())));
        }
        return;
    }
    if job
        .error
        .as_ref()
        .is_some_and(|error| error.grid_limit.is_some())
    {
        if ui.button("View limits").clicked() {
            out.push(Command::Edit(Action::Job(job.id.clone())));
        }
        return;
    }
    let compatible = job.capability == Task::InspectMesh
        || (job.backend.is_none_or(|v| v == worker.backend)
            && job.settings.validate_for(worker.backend).is_ok());
    if !worker.running || worker.stopping || !compatible {
        if ui
            .button("Set up worker")
            .on_hover_text(
                "Start the matching worker in Setup, then return here to retry this revision",
            )
            .clicked()
        {
            out.push(Command::Edit(Action::JobSetup(job.id.clone())));
        }
        return;
    }
    let retry = matches!(job.state, JobState::Cancelled | JobState::Failed);
    if !retry
        && job.backend == Some(Backend::NativeKandinsky)
        && job.capability == Task::GenerateMesh
    {
        if job.can_add_textures()
            && ui
                .button("Add textures")
                .on_hover_text(
                    "Use this shape and its source for a new textured GLB. Skip the shape passes.",
                )
                .clicked()
        {
            out.push(Command::Edit(Action::AddTextures(job.id.clone())));
        }
        if ui
            .button(if job.geometry_source.is_some() {
                "Redo textures"
            } else {
                "Run again"
            })
            .on_hover_text(if job.geometry_source.is_some() {
                "Repeat the texture passes from the same shape, source and settings."
            } else {
                "Run all selected passes from the saved image and settings, including geometry."
            })
            .clicked()
        {
            out.push(Command::Edit(Action::StartOver(job.id.clone())));
        }
        return;
    }
    let title = if retry { "Retry" } else { "New revision" };
    if ui.button(title).clicked() {
        out.push(Command::Edit(Action::Retry(job.id.clone())));
    }
    if retry && job.capability == Task::GenerateMesh && worker.backend.native()
        && ui.button(if job.geometry_source.is_some() { "Restart textures" } else { "Start over" })
            .on_hover_text("Repeat from the saved inputs without checkpoints. A texture revision keeps its original shape.")
            .clicked()
    {
        out.push(Command::Edit(Action::StartOver(job.id.clone())));
    }
}

fn gpu_history(ui: &mut Ui, job: &JobSnapshot) {
    let stages = job.measured_gpu_stages();
    if let Some(peak) = stages.iter().map(|s| s.peak_reserved_bytes).max() {
        #[expect(
            clippy::cast_precision_loss,
            reason = "Only for readable binary units. The SDK retains raw byte counters"
        )]
        let bytes = Progress::size(peak as f64);
        let n = stages.len();
        let count = if n == 1 {
            "1 stage".to_owned()
        } else {
            format!("{n} stages")
        };
        ui.label(muted(format!("Peak GPU memory reserved   {bytes}   ·   {count}")))
            .on_hover_text("Highest reserve in this job’s completed device stages. Excludes other apps and driver memory.");
    }
}

fn worker(ui: &mut Ui, state: &Snapshot, setup: &Setup, out: &mut Vec<Command>) {
    let runtime = &state.worker;
    if runtime.running && runtime.backend == Backend::NativeKandinsky {
        ui.label(muted("Stop the Kandinsky3D worker to switch to TRELLIS.2."));
    }
    let can_start =
        (setup.weight_issue.is_none() || setup.alternative.is_some()) && setup.gpu_issue.is_none();
    if let Some(issue) = &setup.gpu_issue
        && runtime.reason.as_ref() != Some(issue)
    {
        ui.colored_label(WARN, issue);
    }
    if runtime.running {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                MINT,
                format!(
                    "{} worker   ·   capacity {}",
                    runtime.backend.name(),
                    runtime.capacity
                ),
            );
            if let Some(variant) = runtime.loaded {
                let resource = if runtime.backend.full_cuda() {
                    "session"
                } else {
                    "resident"
                };
                ui.label(format!("{} {resource}", variant.name()));
            }
            if ui
                .add_enabled(!runtime.stopping, egui::Button::new("Stop worker"))
                .clicked()
            {
                out.push(Command::Edit(Action::Stop));
            }
        });
    } else {
        ui.label(
            RichText::new("TRELLIS.2    ·    Worker stopped")
                .size(17.)
                .color(TEXT),
        );
        ui.label(muted(
            if setup.weight_issue.is_none()
                && setup.native_issue.is_none()
                && setup.gpu_issue.is_none()
            {
                "Local files and native worker found. Choose Start session to generate on the GPU."
            } else {
                "Choose a worker for this profile. Use Check GPU to see available memory."
            },
        ));
        ui.add_space(6.);
        worker_choices(ui, setup.native_issue.is_none(), can_start, out);
    }
    if let Some(reason) = runtime.reason.as_deref().filter(|r| *r != "Worker stopped") {
        ui.colored_label(WARN, reason);
    }
    ui.add_space(6.);
    if let Some(issue) = &setup.native_issue {
        ui.label(muted(format!("Rust worker unavailable · {issue}")));
    } else {
        ui.label(muted("Native workers need 21 GiB free RAM and Windows commit at startup. CUDA uses Turbo on an RTX 4090."));
    }
    ui.label(muted("GPU workers check for games, free memory and the shared lock before loading. Idle models release after 90 seconds by default."));
}

fn worker_choices(ui: &mut Ui, native: bool, can_start: bool, out: &mut Vec<Command>) {
    let options = [
        (
            Backend::NativeCudaSession,
            "Start session",
            "Rust with BF16 on GPU. One CUDA context for all nine passes. Requires the optional kernel.",
        ),
        (
            Backend::Reference,
            "Start reference",
            "Isolated Python on GPU. Requires a running rootless Podman machine.",
        ),
        (
            Backend::NativeCpu,
            "Start CPU worker",
            "Rust on CPU with Turbo or Stock. Generation can take several hours.",
        ),
        (
            Backend::Inspect,
            "Inspect only",
            "Queue GLB checks without model weights.",
        ),
        (
            Backend::NativeCudaBf16,
            "Start CUDA BF16",
            "BF16 sampling with float32 decoding. Requires the optional kernel.",
        ),
        (
            Backend::NativeCudaBf16Vae,
            "Start BF16 VAE",
            "BF16 with a separate CUDA process for each pass. Requires the optional kernel.",
        ),
        (
            Backend::NativeCudaFull,
            "Start full CUDA",
            "All nine neural passes on GPU with float32 inference.",
        ),
        (
            Backend::NativeCuda,
            "Start CUDA worker",
            "Seven GPU passes. Encode the image and decode the structure on CPU.",
        ),
    ];
    let narrow = ui.available_width() < 420.;
    let width = if narrow {
        ui.available_width().min(180.)
    } else {
        156.
    };
    let mut requested = None;
    for (backend, name, description) in options {
        if backend == Backend::NativeCudaBf16 {
            ui.add_space(4.);
            caption(ui, "OTHER CUDA OPTIONS");
        }
        let enabled = match backend {
            Backend::Inspect => true,
            Backend::Reference => can_start,
            _ => native && can_start,
        };
        let mut start = |ui: &mut Ui| {
            let response = if backend == Backend::NativeCudaSession {
                primary(ui, name, width, enabled)
            } else {
                ui.add_enabled(
                    enabled,
                    egui::Button::new(name).min_size(Vec2::new(width, 28.)),
                )
            };
            if response
                .on_hover_text(format!("worker start --backend {}", backend.name()))
                .clicked()
            {
                requested = Some(backend);
            }
        };
        if narrow {
            start(ui);
            ui.label(muted(description));
            ui.add_space(4.);
        } else {
            ui.horizontal(|ui| {
                start(ui);
                ui.add(egui::Label::new(muted(description)).wrap());
            });
        }
    }
    if let Some(backend) = requested {
        out.push(Command::Edit(Action::Start(backend)));
    }
}

fn configuration(ui: &mut Ui, setup: &Setup, out: &mut Vec<Command>) {
    caption(ui, "LOCAL WEIGHTS");
    if let Some(error) = &setup.weight_issue {
        ui.colored_label(WARN, error);
        if let Some(variant) = setup.alternative {
            ui.label(muted(format!(
                "{} is available. Select it on the Input page before generating.",
                variant.name()
            )));
        }
    } else {
        ui.colored_label(
            MINT,
            format!(
                "{}   ·   4 file sizes match   ·   full verification at load",
                setup.variant.name()
            ),
        );
    }
    for (name, path, picker) in [
        (
            "Choose weights folder",
            &setup.config.weights,
            Picker::Weights,
        ),
        ("Choose DINOv3 file", &setup.config.dino, Picker::Dino),
    ] {
        if ui.button(name).clicked() {
            out.push(Command::Pick(picker));
        }
        let label = path.display().to_string();
        ui.add(egui::Label::new(muted(&label)).truncate())
            .on_hover_text(&label);
        ui.add_space(4.);
    }
    ui.add_space(8.);
    caption(ui, "PODMAN CONNECTION");
    let current = setup.config.machine.as_deref().unwrap_or_default();
    let key = ui.id().with(("machine-name", current));
    let mut draft = ui
        .data_mut(|data| data.get_temp::<String>(key))
        .unwrap_or_else(|| current.to_owned());
    ui.horizontal_wrapped(|ui| {
        let width = ui.available_width().clamp(80., 310.);
        if ui
            .add(
                egui::TextEdit::singleline(&mut draft)
                    .desired_width(width)
                    .hint_text("Default running machine"),
            )
            .changed()
        {
            ui.data_mut(|data| data.insert_temp(key, draft.clone()));
        }
        if ui
            .add_enabled(draft.trim() != current, egui::Button::new("Save"))
            .clicked()
        {
            out.push(Command::Edit(Action::Configure(ConfigChange::Machine(
                draft.trim().to_owned(),
            ))));
            ui.data_mut(|data| data.remove::<String>(key));
        }
        if ui
            .add_enabled(!current.is_empty(), egui::Button::new("Use default"))
            .clicked()
        {
            out.push(Command::Edit(Action::Configure(ConfigChange::Machine(
                String::new(),
            ))));
            ui.data_mut(|data| data.remove::<String>(key));
        }
    });
    ui.horizontal_wrapped(|ui| {
        if ui.button("Check files").clicked() {
            out.push(Command::Edit(Action::Configure(ConfigChange::Validate)));
        }
        if ui.button("Restore discovery").clicked() {
            out.push(Command::Edit(Action::Configure(ConfigChange::Reset)));
            ui.data_mut(|data| data.remove::<String>(key));
        }
    });
}

fn maps(ui: &mut Ui, report: &Inspection, images: &Images, out: &mut Vec<Command>) {
    ui.heading("Material maps");
    if report.embedded_maps.is_empty() {
        ui.label(muted(
            "Geometry only. The viewport uses neutral shading. This file has no UVs or textures.",
        ));
        return;
    }
    ui.label(muted(format!(
        "Two embedded PNGs   ·   {} × {} px",
        report.texture_size[0], report.texture_size[1]
    )));
    ui.add_space(6.);
    let card = |ui: &mut Ui, i: usize, title: &str, part: ExportPart, out: &mut Vec<Command>| {
        if let Some(texture) = &images.maps[i] {
            ui.horizontal(|ui| {
                ui.strong(title);
                if button(ui, "Save PNG", false).clicked() {
                    out.push(Command::Pick(Picker::Save(part)));
                }
            });
            let side = ui.available_width().min(380.);
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(side), egui::Sense::hover());
            fit(texture, ui, rect);
        }
    };
    if ui.available_width() > 535. {
        ui.columns(2, |cols| {
            card(&mut cols[0], 0, "Base color", ExportPart::BaseColor, out);
            card(
                &mut cols[1],
                1,
                "Metallic & roughness",
                ExportPart::MetallicRoughness,
                out,
            );
        });
    } else {
        card(ui, 0, "Base color", ExportPart::BaseColor, out);
        card(
            ui,
            1,
            "Metallic & roughness",
            ExportPart::MetallicRoughness,
            out,
        );
    }
}
fn intersections(ui: &mut Ui, report: &OverlapReport, textured: bool, out: &mut Vec<Command>) {
    ui.horizontal_wrapped(|ui| {
        ui.heading("Intersections");
        if ui.button("Back to topology").clicked() {
            out.push(Command::Edit(Action::Navigate(Page::Topology)));
        }
    });
    ui.label(muted(
        "Counts include triangle interiors only. Edges and point contacts are excluded.",
    ));
    ui.add_space(10.);
    let mut section = |ui: &mut Ui, title: &str, counts: &OverlapCounts, coplanar: bool| {
        ui.group(|ui| {
            ui.set_min_width(ui.available_width());
            ui.spacing_mut().interact_size.y = 19.;
            ui.spacing_mut().item_spacing.y = 4.;
            ui.strong(title);
            let color = if !counts.complete || counts.overlapping_pairs > 0 {
                WARN
            } else {
                MINT
            };
            ui.colored_label(
                color,
                RichText::new(format!("{} pairs", count(counts.overlapping_pairs))).size(22.),
            );
            if counts.complete {
                ui.label(muted("Search complete"));
            } else {
                ui.colored_label(WARN, "Work limit reached. Counts are lower bounds.");
            }
            ui.separator();
            for (key, value) in [
                ("Affected faces", count(counts.affected_triangles)),
                ("Faces checked", count(counts.examined_triangles)),
                ("Degenerate faces skipped", count(counts.skipped_degenerate)),
                ("Pairs tested", count(counts.tested_pairs)),
            ] {
                ui.horizontal_wrapped(|ui| {
                    ui.label(muted(key));
                    ui.label(value);
                });
            }
            if coplanar {
                ui.horizontal_wrapped(|ui| {
                    ui.label(muted("Coplanar pairs"));
                    ui.label(count(counts.coplanar_pairs));
                });
            }
            if !counts.examples.is_empty() {
                ui.add_space(6.);
                ui.label(muted("Select a pair · zero-based face IDs"));
                ui.horizontal_wrapped(|ui| {
                    for [a, b] in &counts.examples {
                        if ui
                            .small_button(RichText::new(format!("{a} × {b}")).monospace())
                            .clicked()
                        {
                            out.push(Command::Edit(Action::Pair([*a, *b])));
                        }
                    }
                });
            }
        });
    };
    if !textured {
        section(ui, "Surface intersections", &report.geometry, true);
        ui.label(muted("Geometry only. No UV check applies."));
        return;
    }
    if ui.available_width() >= 570. {
        ui.columns(2, |cols| {
            section(
                &mut cols[0],
                "Surface intersections",
                &report.geometry,
                true,
            );
            section(&mut cols[1], "UV overlaps", &report.uv, false);
        });
    } else {
        section(ui, "Surface intersections", &report.geometry, true);
        ui.add_space(8.);
        section(ui, "UV overlaps", &report.uv, false);
    }
    ui.add_space(8.);
    ui.label(muted("Intentional UV stacking can share texture space. Review the affected faces before changing a model."));
}

fn topology_header(ui: &mut Ui, report: &Inspection, out: &mut Vec<Command>) {
    ui.horizontal_wrapped(|ui| {
        ui.heading("Topology audit");
        let label = if report.overlaps.is_some() {
            "View intersections"
        } else {
            "Check intersections"
        };
        if ui.button(label).clicked() {
            out.push(Command::Edit(Action::Navigate(Page::Overlaps)));
        }
    });
    if report.supports_indexing() {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Export indexed GLB").clicked() {
                out.push(Command::Pick(Picker::Save(ExportPart::Indexed)));
            }
            ui.label(muted("Shares identical vertices and keeps UV seams."));
        });
    }
    if report.review.is_empty() {
        ui.colored_label(
            MINT,
            if report.overlaps.is_some() {
                "No topology or intersection flags"
            } else {
                "No standard topology flags"
            },
        );
    } else {
        ui.colored_label(WARN, "Review this geometry before export");
        if let Some(scan) = &report.overlaps {
            ui.label(format!(
                "{} surface pairs   ·   {} UV pairs",
                count(scan.geometry.overlapping_pairs),
                count(scan.uv.overlapping_pairs)
            ));
            if !scan.geometry.complete || !scan.uv.complete {
                ui.colored_label(WARN, "Partial intersection results");
            }
        }
    }
    ui.label(muted(if report.embedded_maps.is_empty() {
        "Geometry only. Shading normals are generated for the viewport."
    } else {
        "Counts use exact positions welded across UV seams."
    }));
    ui.add_space(8.);
}

pub(super) fn inspect(
    ui: &mut Ui,
    r: Rect,
    frame: &Frame,
    images: &Images,
    out: &mut Vec<Command>,
) {
    ui.painter().rect_filled(r, 10, PANEL);
    let mut page = area(ui, "inspection", r.shrink2(Vec2::new(18., 16.)), false);
    let Some(report) = &frame.window.inspection else {
        page.label("Open a textured GLB to inspect its geometry and maps.");
        if page.button("Open GLB").clicked() {
            out.push(Command::Pick(Picker::Glb));
        }
        return;
    };
    ScrollArea::vertical()
        .id_salt((
            "inspection",
            frame.window.state.studio.current().page.label(),
            frame.window.pair.is_some(),
        ))
        .auto_shrink([false, false])
        .show(&mut page, |ui| {
            if frame.window.state.studio.current().page == Page::Textures {
                maps(ui, report, images, out);
            } else if frame.window.state.studio.current().page == Page::Overlaps
                && let Some(scan) = &report.overlaps
            {
                if let Some(pair) = &frame.window.pair {
                    super::pair_view::detail(
                        ui,
                        r.height() - 32.,
                        pair,
                        scan,
                        frame.window.state.studio.current().camera,
                        images.maps[0].as_ref().map(egui::TextureHandle::id),
                        out,
                    );
                } else {
                    intersections(ui, scan, !report.embedded_maps.is_empty(), out);
                }
            } else {
                topology_header(ui, report, out);
                let rows = [
                    ("Triangles", report.triangles, false),
                    ("Vertices", report.vertices, false),
                    ("Welded positions", report.welded_vertices, false),
                    ("Components", report.components, false),
                    ("Boundary edges", report.boundary_edges, true),
                    ("Non-manifold edges", report.nonmanifold_edges, true),
                    ("Winding conflicts", report.winding_conflicts, true),
                    ("Split vertex fans", report.split_fan_vertices, true),
                    ("Opposed normals", report.opposed_normals, true),
                    ("Collapsed faces", report.degenerate_triangles, true),
                    ("Collapsed UVs", report.zero_uv_triangles, true),
                    ("Non-unit normals", report.non_unit_normals, true),
                    ("Inward shells", report.negative_volume_components, true),
                ];
                let table = |ui: &mut Ui, index: usize, group: &[(&str, usize, bool)]| {
                    Grid::new(("topology-table", index))
                        .min_col_width(86.)
                        .spacing(Vec2::new(20., 10.))
                        .striped(true)
                        .show(ui, |ui| {
                            for &(name, value, alert) in group {
                                if report.embedded_maps.is_empty()
                                    && matches!(
                                        name,
                                        "Opposed normals" | "Collapsed UVs" | "Non-unit normals"
                                    )
                                {
                                    continue;
                                }
                                ui.label(name);
                                ui.colored_label(
                                    if alert && value > 0 { WARN } else { TEXT },
                                    count(value),
                                );
                                ui.end_row();
                            }
                        });
                };
                if ui.available_width() > 545. {
                    ui.columns(2, |cols| {
                        table(&mut cols[0], 0, &rows[..7]);
                        table(&mut cols[1], 1, &rows[7..]);
                    });
                } else {
                    table(ui, 0, &rows);
                }
                ui.add_space(12.);
                if report.overlaps.is_none() {
                    ui.label(muted(
                        "Run Check intersections for crossing surfaces and UV overlaps.",
                    ));
                }
            }
        });
}
