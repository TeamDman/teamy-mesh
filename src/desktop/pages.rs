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
use super::theme::fit;
use super::theme::muted;
use super::theme::primary;
use super::theme::short;
use super::views::area;
use crate::asset::ExportPart;
use crate::asset::Inspection;
use crate::sdk::Backend;
use crate::sdk::JobSnapshot;
use crate::sdk::JobState;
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
    ScrollArea::vertical().id_salt(if jobs{"job-list"}else{"settings-page"}).auto_shrink([false,false]).show(&mut page,|ui|{
        ui.set_max_width(ui.available_width().min(870.));
        ui.horizontal_wrapped(|ui|{
            ui.heading(if jobs{"Jobs & revisions"}else{"Generation worker"});
            if button(ui,"Refresh",false).clicked(){out.push(Command::Edit(Action::Refresh));}
            if !jobs && ui.add_enabled(!frame.worker_busy,egui::Button::new("Check GPU")).clicked(){
                out.push(Command::Edit(Action::Admission));
            }
        });
        ui.add_space(8.);
        if jobs{
            revisions(ui,state,out);
        }else if let Some(setup)=&state.setup{
            if let Some(notice)=&state.notice {
                ui.label(RichText::new(notice).color(TEXT));
                ui.add_space(8.);
            }
            ui.add_enabled_ui(!frame.worker_busy,|ui|worker(ui,state,setup,out));
            if frame.worker_busy { ui.label(muted("Checking setup…")); }
            ui.add_space(12.);
            ui.separator();
            ui.add_space(6.);
            ui.add_enabled_ui(!state.worker.running && !frame.worker_busy,|ui|configuration(ui,setup,out));
            if state.worker.running{ ui.label(muted("Stop the worker before changing files or connection.")); }
            ui.add_space(12.);
            caption(ui,"INPUT & OUTPUT");
            ui.label("Choose a single RGBA PNG with a transparent background, 2 to 4,096 pixels per side.");
            ui.label(muted("Each export has its own revision folder. A flagged GLB is named review.glb. Preview, inspection and export work without model weights."));
        }
    });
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
            ui.label(muted(format!(
                "{}    ·    {}",
                job.stage,
                job.progress.label()
            )));
            if let Some(stage) = &job.stage_progress {
                ui.label(muted(stage.label()));
            }
            gpu_history(ui,job);
            if let Some(step) = job.last_checkpoint {
                ui.label(muted(step.label())).on_hover_text(
                    "A native retry checks the device, saved steps and their inputs before resuming.",
                );
            }
            if let Some(result) = &job.result {
                ui.horizontal_wrapped(|ui| {
                    ui.label(format!("{} triangles", result.inspection.triangles));
                    if result.review.is_empty() {
                        ui.colored_label(MINT, "Topology clear");
                    } else {
                        ui.colored_label(WARN, format!("{} review flags", result.review.len()));
                    }
                    if result.reused_decode == Some(true) {
                        ui.label(muted("Reused geometry and materials"));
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
            out.push(Command::Edit(Action::Navigate(Page::Setup)));
        }
        return;
    }
    let retry = matches!(job.state, JobState::Cancelled | JobState::Failed);
    let title = if retry { "Retry" } else { "New revision" };
    if ui.button(title).clicked() {
        out.push(Command::Edit(Action::Retry(job.id.clone())));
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
    let compact = ui.available_width() < 635.;
    ui.label(
        RichText::new(if compact {
            "TRELLIS.2   /   offline"
        } else {
            "TRELLIS.2   /   local generation"
        })
        .size(17.)
        .color(TEXT),
    );
    if !compact {
        ui.label(muted(
            "Run Rust on CPU, try CUDA with Turbo weights, or use the isolated Python reference. All use local weights offline.",
        ));
    }
    ui.add_space(8.);
    let runtime = &state.worker;
    let can_start =
        (setup.weight_issue.is_none() || setup.alternative.is_some()) && setup.gpu_issue.is_none();
    if let Some(issue) = &setup.gpu_issue
        && runtime.reason.as_ref() != Some(issue)
    {
        ui.colored_label(WARN, issue);
    }
    ui.horizontal_wrapped(|ui| {
        if runtime.running {
            ui.colored_label(
                MINT,
                format!(
                    "{} worker   ·   capacity {}",
                    runtime.backend.name(),
                    runtime.capacity
                ),
            );
            if let Some(variant) = runtime.loaded {
                let resource = if runtime.backend == Backend::NativeCudaFull {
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
        } else {
            worker_choices(ui, compact, setup.native_issue.is_none(), can_start, out);
        }
    });
    if let Some(reason) = runtime.reason.as_deref().filter(|r| *r != "Worker stopped") {
        ui.colored_label(WARN, reason);
    }
    ui.add_space(6.);
    if let Some(issue) = &setup.native_issue {
        ui.label(muted(format!("Rust worker unavailable · {issue}")));
    } else {
        ui.label(muted("Rust needs 21 GiB free RAM. Allow several hours on CPU. CUDA runs Turbo sampling and sparse decoding on an RTX 4090. Full CUDA adds image encoding and dense decoding. Both export on CPU. The Python reference needs a running rootless Podman machine."));
    }
    ui.label(muted("The GPU check is a snapshot. The worker rechecks game activity, memory and the shared lock before loading. Idle weights release after 90 seconds by default."));
}

fn worker_choices(
    ui: &mut Ui,
    compact: bool,
    native: bool,
    can_start: bool,
    out: &mut Vec<Command>,
) {
    if primary(
        ui,
        if compact {
            "Start CPU"
        } else {
            "Start CPU worker"
        },
        if compact { 93. } else { 134. },
        native && can_start,
    )
    .on_hover_text("Start the native Rust worker on CPU")
    .clicked()
    {
        out.push(Command::Edit(Action::Start(Backend::NativeCpu)));
    }
    if ui
        .add_enabled(
            native && can_start,
            egui::Button::new(if compact {
                "Start CUDA"
            } else {
                "Start CUDA worker"
            }),
        )
        .on_hover_text("Run Turbo sampling and sparse decoding on CUDA. Keep image encoding and dense decoding on CPU.")
        .clicked()
    {
        out.push(Command::Edit(Action::Start(Backend::NativeCuda)));
    }
    if ui
        .add_enabled(
            native && can_start,
            egui::Button::new(if compact {
                "Full CUDA"
            } else {
                "Start full CUDA"
            }),
        )
        .on_hover_text(
            "Run all nine Turbo neural passes on CUDA, including image encoding. Export on CPU.",
        )
        .clicked()
    {
        out.push(Command::Edit(Action::Start(Backend::NativeCudaFull)));
    }
    if ui
        .add_enabled(
            can_start,
            egui::Button::new(if compact {
                "Reference"
            } else {
                "Start reference worker"
            }),
        )
        .on_hover_text("Start the isolated Python GPU reference in rootless Podman")
        .clicked()
    {
        out.push(Command::Edit(Action::Start(Backend::Reference)));
    }
    if ui
        .button("Inspect only")
        .on_hover_text("Start an inspection queue without model weights")
        .clicked()
    {
        out.push(Command::Edit(Action::Start(Backend::Inspect)));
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
        ui.horizontal_wrapped(|ui| {
            if ui.button(name).clicked() {
                out.push(Command::Pick(picker));
            }
            short(ui, &path.display().to_string());
        });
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
        .auto_shrink([false, false])
        .show(&mut page, |ui| {
            if frame.window.state.studio.current().page == Page::Textures {
                maps(ui, report, images, out);
            } else {
                ui.heading("Topology audit");
                if report.review.is_empty() {
                    ui.colored_label(MINT, "No flagged geometry defects");
                } else {
                    ui.colored_label(WARN, "Review this geometry before export");
                }
                ui.label(muted("Counts use exact positions welded across UV seams."));
                ui.add_space(8.);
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
                                ui.label(name);
                                ui.colored_label(
                                    if alert && value > 0 { WARN } else { TEXT },
                                    value.to_string(),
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
                ui.label(muted(
                    "Inspect self-intersections and overlapping UVs separately.",
                ));
            }
        });
}
