use super::command::Command;
use super::controls;
use super::frame::Frame;
use super::images::Images;
use super::job_progress::elapsed;
use super::pages;
use super::picker::Picker;
use super::theme::BG;
use super::theme::ERR;
use super::theme::LINE;
use super::theme::MINT;
use super::theme::MUTED;
use super::theme::PANEL;
use super::theme::TEXT;
use super::theme::button;
use super::theme::label;
use super::theme::logo;
use super::theme::muted;
use super::theme::nav_arrow;
use super::theme::primary;
use super::viewport;
use crate::asset::ExportPart;
use crate::preview::Camera;
use crate::sdk::Backend;
use crate::sdk::JobSnapshot;
use crate::sdk::ModelProfile;
use crate::studio::Action;
use crate::studio::CutoutChange;
use crate::studio::Page;
use crate::studio::Resource;
use eframe::egui::Align;
use eframe::egui::Align2;
use eframe::egui::ComboBox;
use eframe::egui::Layout;
use eframe::egui::Pos2;
use eframe::egui::Rect;
use eframe::egui::RichText;
use eframe::egui::Stroke;
use eframe::egui::Ui;
use eframe::egui::UiBuilder;
use eframe::egui::Vec2;
use eframe::egui::{self};

pub(super) fn area(ui: &mut Ui, id: &str, r: Rect, horizontal: bool) -> Ui {
    let layout = if horizontal {
        Layout::left_to_right(Align::Center)
    } else {
        Layout::top_down(Align::Min)
    };
    let mut child = ui.new_child(UiBuilder::new().id_salt(id).max_rect(r).layout(layout));
    child.set_clip_rect(r.intersect(ui.clip_rect()));
    child
}

fn draw_header(
    ui: &mut Ui,
    header: Rect,
    narrow: bool,
    page: Page,
    glb: bool,
    cmds: &mut Vec<Command>,
) {
    let mut top = area(
        ui,
        "header",
        header.shrink2(Vec2::new(if narrow { 8. } else { 17. }, 0.)),
        true,
    );
    logo(&mut top);
    top.label(
        RichText::new(if narrow { "Mesh" } else { "Teamy Mesh" })
            .size(18.)
            .strong()
            .color(TEXT),
    );
    if !narrow {
        top.add_space(12.);
    }
    for (target, title) in [
        (Page::Viewport, "Studio"),
        (Page::Jobs, "Jobs"),
        (Page::Setup, "Setup"),
    ] {
        let active = target == page
            || target == Page::Viewport
                && matches!(
                    page,
                    Page::Topology
                        | Page::Overlaps
                        | Page::Textures
                        | Page::Input
                        | Page::Cutout
                        | Page::Volume
                        | Page::Compare
                        | Page::Timing
                        | Page::ExportTiming
                );
        if button(&mut top, title, active).clicked() {
            cmds.push(Command::Edit(Action::Navigate(target)));
        }
    }
    top.with_layout(Layout::right_to_left(Align::Center), |ui| {
        if primary(
            ui,
            if narrow { "Export" } else { "Export GLB" },
            if narrow { 62. } else { 100. },
            glb,
        )
        .clicked()
        {
            cmds.push(Command::Pick(Picker::Save(ExportPart::Model)));
        }
        if button(ui, "Open GLB", false).clicked() {
            cmds.push(Command::Pick(Picker::Glb));
        }
    });
}

fn tabs_bar(ui: &mut Ui, tabs: Rect, frame: &Frame, cmds: &mut Vec<Command>) {
    let s = &frame.window.state.studio;
    let tab = s.current();
    let mut tabbar = area(ui, "tabs", tabs.shrink2(Vec2::new(10., 1.)), true);
    tabbar.spacing_mut().item_spacing.x = 4.;
    if nav_arrow(&mut tabbar, false, !tab.back.is_empty()).clicked() {
        cmds.push(Command::Edit(Action::Back));
    }
    if nav_arrow(&mut tabbar, true, !tab.forward.is_empty()).clicked() {
        cmds.push(Command::Edit(Action::Forward));
    }
    tabbar.separator();
    if button(&mut tabbar, "+", false)
        .on_hover_text("New model tab")
        .clicked()
    {
        cmds.push(Command::Edit(Action::New));
    }
    // Keep the active tab and its close button fully accessible at any
    // scale. The same select/close actions back the compact tab picker.
    let mut available = tabbar.available_width();
    let fits = s.tabs.iter().all(|t| {
        let size = tabbar
            .painter()
            .layout_no_wrap(t.resource.title(), egui::FontId::proportional(13.), TEXT)
            .size();
        available -= size.x + 68.;
        available >= 0.
    });
    if fits {
        for (i, t) in s.tabs.iter().enumerate() {
            let name = t.resource.title();
            tabbar.push_id(&t.id, |ui| {
                if button(ui, &name, s.active == i)
                    .on_hover_text(&name)
                    .clicked()
                {
                    cmds.push(Command::Edit(Action::Select(t.id.clone())));
                }
                if ui.small_button("×").on_hover_text("Close tab").clicked() {
                    cmds.push(Command::Edit(Action::CloseTab(t.id.clone())));
                }
            });
        }
    } else {
        let title = format!(
            "{} / {}    {}",
            s.active + 1,
            s.tabs.len(),
            tab.resource.title()
        );
        ComboBox::from_id_salt("resource-picker")
            .width((tabbar.available_width() - 44.).min(460.))
            .truncate()
            .selected_text(RichText::new(title).color(MINT))
            .show_ui(&mut tabbar, |ui| {
                for (i, item) in s.tabs.iter().enumerate() {
                    let title = format!("{}   {}", i + 1, item.resource.title());
                    if ui
                        .selectable_label(s.active == i, title)
                        .on_hover_text(&item.id)
                        .clicked()
                    {
                        cmds.push(Command::Edit(Action::Select(item.id.clone())));
                    }
                }
            })
            .response
            .on_hover_text(tab.resource.title());
        if tabbar
            .small_button("×")
            .on_hover_text("Close active tab")
            .clicked()
        {
            cmds.push(Command::Edit(Action::CloseTab(tab.id.clone())));
        }
    }
    ui.painter()
        .hline(tabs.x_range(), tabs.bottom() - 1., Stroke::new(1., LINE));
}

fn worker_label(frame: &Frame) -> &'static str {
    let state = &frame.window.state;
    if state.worker.stopping && state.worker.running {
        "Worker busy"
    } else if state.worker.running {
        if state.worker.reason.is_some() {
            if state.worker.backend == Backend::NativeCpu {
                "CPU deferred"
            } else {
                "GPU deferred"
            }
        } else if state.worker.active.is_some() {
            if state.worker.backend == Backend::NativeKandinsky {
                "Kandinsky3D job"
            } else if state.worker.backend == Backend::NativeCudaSession {
                "Session job"
            } else if state.worker.backend.bf16_vae() {
                "BF16 VAE job"
            } else if state.worker.backend == Backend::NativeCudaBf16 {
                "CUDA BF16 job"
            } else if state.worker.backend == Backend::NativeCudaFull {
                "Full CUDA job"
            } else if state.worker.backend.cuda() {
                "CUDA job"
            } else if state.worker.backend == Backend::NativeCpu {
                "CPU busy"
            } else {
                "Worker busy"
            }
        } else if state.worker.backend == Backend::NativeKandinsky {
            if state.generation_ready() {
                "Kandinsky3D ready"
            } else {
                "Kandinsky3D idle"
            }
        } else if state.studio.current().settings.profile == ModelProfile::Kandinsky3d
            && state.worker.backend.generates()
        {
            "TRELLIS.2 idle"
        } else if !state.generation_ready() {
            "Inspect only"
        } else if state.worker.backend == Backend::NativeCudaSession {
            "CUDA session"
        } else if state.worker.backend.bf16_vae() {
            "BF16 VAE"
        } else if state.worker.backend == Backend::NativeCudaBf16 {
            "CUDA BF16"
        } else if state.worker.backend == Backend::NativeCudaFull {
            "Full CUDA"
        } else if state.worker.backend.cuda() {
            "CUDA worker"
        } else if state.worker.backend == Backend::NativeCpu {
            if state.worker.loaded.is_some() {
                "CPU loaded"
            } else {
                "CPU ready"
            }
        } else if state.worker.loaded.is_some() {
            "Model loaded"
        } else {
            "Worker ready"
        }
    } else {
        "Worker stopped"
    }
}

fn job_status(job: &JobSnapshot) -> String {
    let status = job.state.name();
    let time = elapsed(job.elapsed_ms);
    if job
        .error
        .as_ref()
        .is_some_and(|error| error.grid_limit.is_some())
    {
        format!("{status}   ·   Grid limit   ·   {time}")
    } else if job.stage.eq_ignore_ascii_case(status) || job.stage.is_empty() {
        format!("{status}   ·   {time}")
    } else {
        format!("{status}   ·   {}   ·   {time}", job.stage)
    }
}

fn setup_status(frame: &Frame) -> String {
    let state = &frame.window.state;
    let tab = state.studio.current();
    if !state.worker.running {
        "Choose a worker for generation".to_owned()
    } else if state.worker.stopping {
        "Waiting for the worker to stop".to_owned()
    } else if let Some(reason) = &state.worker.reason {
        reason.clone()
    } else if state.worker.active.is_some() {
        "Open Jobs to follow the active task".to_owned()
    } else if state.worker.backend.generates() && !state.generation_ready() {
        "Stop this worker to change models".to_owned()
    } else if state.generation_ready() && tab.resource.image.is_some() {
        "Return to Studio to generate from this image".to_owned()
    } else if state.generation_ready() {
        "Open an image in Studio to generate".to_owned()
    } else {
        "Inspection is available".to_owned()
    }
}

fn status_bar(ui: &mut Ui, status: Rect, frame: &Frame, narrow: bool) {
    let state = &frame.window.state;
    let tab = state.studio.current();
    let page = tab.page;
    let status_text = if let Some(msg) = &state.notice {
        msg.clone()
    } else if page == Page::Cutout {
        super::cutout::status(frame)
    } else if let Some(j) = tab
        .resource
        .job
        .as_ref()
        .and_then(|id| state.jobs.iter().find(|job| job.id == *id))
    {
        job_status(j)
    } else if page == Page::Compare {
        if frame.peer.is_some() {
            if narrow {
                "Drag the divider or orbit both models".to_owned()
            } else {
                "Drag the divider to compare     Orbit, pan and zoom move both views     Export saves the left model".to_owned()
            }
        } else {
            "Choose a GLB, tab or revision to compare".to_owned()
        }
    } else if page == Page::Setup {
        setup_status(frame)
    } else if page == Page::Jobs {
        "Open a job ID to inspect a revision".to_owned()
    } else if page == Page::Textures {
        "Export the original embedded PNGs".to_owned()
    } else if page == Page::Overlaps {
        "Contacts along edges and points are excluded".to_owned()
    } else if page == Page::Topology {
        "Counts account for welded UV seams".to_owned()
    } else if let Some(issue) = state.settings_issue() {
        issue
    } else if page == Page::Input && tab.settings.profile == ModelProfile::Kandinsky3d {
        if state.generation_ready() && tab.resource.image.is_some() {
            if tab.settings.kandinsky.textured() {
                "Ready to generate a textured GLB"
            } else {
                "Ready to generate geometry"
            }
        } else if tab.prepared.is_some() {
            "View the prepared canvas in Viewport"
        } else {
            "Choose a PNG to prepare the geometry input"
        }
        .to_owned()
    } else if page == Page::Input && narrow {
        "Scroll for generation and output settings".to_owned()
    } else if frame.model.is_none() {
        if frame.input.is_some() {
            if tab.settings.profile == ModelProfile::Kandinsky3d && !state.generation_ready() {
                if tab.prepared.is_some() {
                    "Geometry input prepared"
                } else {
                    "Image ready for preparation"
                }
                .to_owned()
            } else {
                "Image ready for generation".to_owned()
            }
        } else {
            "Open a PNG or GLB".to_owned()
        }
    } else if !narrow {
        "Drag to orbit     Right-drag to pan     Scroll to zoom     Double-click to fit".to_owned()
    } else {
        "Drag to orbit    Scroll to zoom".to_owned()
    };
    let backend = worker_label(frame);
    let color = if state.worker.running { MINT } else { MUTED };
    ui.painter()
        .circle_filled(status.left_center() + Vec2::new(15., 0.), 3.5, color);
    label(
        ui,
        status.left_center() + Vec2::new(26., 0.),
        Align2::LEFT_CENTER,
        backend,
        12.,
        color,
    );
    let mut status_ui = area(
        ui,
        "status",
        Rect::from_min_max(
            status.min + Vec2::new(148., 0.),
            status.max - Vec2::new(12., 0.),
        ),
        true,
    );
    status_ui
        .add(egui::Label::new(muted(status_text.lines().next().unwrap_or_default())).truncate())
        .on_hover_text(status_text);
}

fn work_area(
    ui: &mut Ui,
    body: Rect,
    frame: &Frame,
    images: &Images,
    camera: Camera,
    cmds: &mut Vec<Command>,
) {
    let rect = ui.max_rect();
    let page = frame.window.state.studio.current().page;
    let height = rect.height();
    let narrow = rect.width() < 790.;
    if page == Page::Cutout {
        super::cutout::draw(ui, body, frame, images, cmds);
    } else if page == Page::Jobs || page == Page::Setup {
        pages::workspace(ui, body, frame, cmds);
    } else {
        let mut work = body;
        if !narrow {
            let side = if rect.width() > 1150. { 300. } else { 268. };
            let controls_rect = Rect::from_min_size(body.min, Vec2::new(side, body.height()));
            controls::draw(ui, controls_rect, frame, images, cmds);
            work.min.x += side;
        }
        let nav = Rect::from_min_size(
            work.min,
            Vec2::new(work.width(), if height < 500. { 36. } else { 46. }),
        );
        let mut nav_ui = area(ui, "sections", nav.shrink2(Vec2::new(10., 0.)), true);
        nav_ui.spacing_mut().item_spacing.x = 4.;
        if narrow && button(&mut nav_ui, "Input", page == Page::Input).clicked() {
            cmds.push(Command::Edit(Action::Navigate(Page::Input)));
        }
        let resource = &frame.window.state.studio.current().resource;
        let volume = frame.window.state.volume().or(frame.window.volume.as_ref());
        for target in [
            Page::Viewport,
            Page::Volume,
            Page::Topology,
            Page::Textures,
            Page::Compare,
            Page::Timing,
        ] {
            if target == Page::Timing && resource.job.is_none() && page != target {
                continue;
            }
            if target == Page::Compare && resource.glb.is_none() && page != target {
                continue;
            }
            if target == Page::Volume
                && volume.is_none()
                && resource.volume.is_none()
                && page != target
            {
                continue;
            }
            let active = target == page
                || target == Page::Topology && page == Page::Overlaps
                || target == Page::Timing && page == Page::ExportTiming
                || page == Page::Input && !narrow && target == Page::Viewport;
            let name = if narrow && nav.width() < 540. {
                match target {
                    Page::Viewport => "View",
                    Page::Volume => "Grid",
                    Page::Topology => "Audit",
                    Page::Textures => "Maps",
                    Page::Compare => "A/B",
                    _ => target.label(),
                }
            } else if target == Page::Viewport
                && volume.is_some()
                && resource.job.is_some()
                && resource.glb.is_none()
            {
                "Progress"
            } else {
                target.label()
            };
            if button(&mut nav_ui, name, active).clicked() {
                cmds.push(Command::Edit(Action::Navigate(target)));
            }
        }
        if nav_ui.available_width() > 130. {
            nav_ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let note = frame.window.inspection.as_ref().map_or_else(
                    || {
                        volume
                            .map_or_else(|| "No mesh".into(), |grid| format!("{}³ grid", grid.side))
                    },
                    |report| format!("{} triangles", super::theme::count(report.triangles)),
                );
                ui.label(muted(note));
            });
        }
        work.min.y = nav.bottom();
        work = work.shrink2(Vec2::new(10., 5.));
        match page {
            Page::Input if narrow => controls::draw(ui, work, frame, images, cmds),
            Page::Topology | Page::Overlaps | Page::Textures => {
                pages::inspect(ui, work, frame, images, cmds);
            }
            Page::Timing | Page::ExportTiming => super::timing::draw(ui, work, frame, cmds),
            _ => viewport::draw(ui, work, frame, images, camera, cmds),
        }
    }
}

pub(super) fn draw(
    ui: &mut Ui,
    frame: &Frame,
    images: &Images,
    camera: Camera,
    issue: Option<&str>,
) -> Vec<Command> {
    let mut cmds = Vec::new();
    let rect = ui.max_rect();
    let narrow = rect.width() < 790.;
    let height = rect.height();
    let state = &frame.window.state;
    let s = &state.studio;
    let tab = s.current();
    let page = tab.page;
    let glb = tab.resource.glb.is_some() && frame.window.inspection.is_some();
    let (header_height, tabs_height, status_height) = if height < 500. {
        (40., 32., 24.)
    } else {
        (52., 40., 30.)
    };
    let band = |y: f32, h: f32| {
        Rect::from_min_size(rect.min + Vec2::new(0., y), Vec2::new(rect.width(), h))
    };
    let header = band(0., header_height);
    let tabs = band(header_height, tabs_height);
    let status = band(height - status_height, status_height);
    let message = issue.or(frame.window.error.as_deref());
    let warning = message.map(|_| band(height - status_height - 34., 34.));
    let body = Rect::from_min_max(
        tabs.left_bottom(),
        Pos2::new(rect.right(), warning.map_or(status.top(), |w| w.top())),
    );
    ui.painter().rect_filled(rect, 0, BG);
    ui.painter().rect_filled(header, 0, PANEL);
    ui.painter().rect_filled(status, 0, PANEL);
    draw_header(ui, header, narrow, page, glb, &mut cmds);
    tabs_bar(ui, tabs, frame, &mut cmds);
    if let Some(text) = message
        && let Some(w) = warning
    {
        ui.painter()
            .rect_filled(w, 0, egui::Color32::from_rgb(64, 34, 42));
        let mut line = area(ui, "problem", w.shrink2(Vec2::new(12., 0.)), true);
        line.add(egui::Label::new(RichText::new(text).size(13.).color(ERR)).truncate())
            .on_hover_text(text);
    }
    status_bar(ui, status, frame, narrow);
    work_area(ui, body, frame, images, camera, &mut cmds);
    ui.input(|i| {
        for file in &i.raw.dropped_files {
            let path = file.path().to_path_buf();
            let action = if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("glb"))
            {
                Action::Open(Resource {
                    glb: Some(path),
                    ..Resource::default()
                })
            } else if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("u8"))
            {
                Action::Open(Resource {
                    volume: Some(path),
                    ..Resource::default()
                })
            } else if page == Page::Cutout {
                Action::Cutout(CutoutChange {
                    image: Some(path),
                    ..CutoutChange::default()
                })
            } else {
                Action::Image(path)
            };
            cmds.push(Command::Edit(action));
        }
    });
    cmds
}
