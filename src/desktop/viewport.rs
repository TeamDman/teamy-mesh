use super::command::Command;
use super::frame::Frame;
use super::images::Images;
use super::job_progress;
use super::picker::Picker;
use super::theme::DARK_MINT;
use super::theme::ERR;
use super::theme::LINE;
use super::theme::MINT;
use super::theme::MUTED;
use super::theme::TEXT;
use super::theme::WARN;
use super::theme::button;
use super::theme::count;
use super::theme::fit;
use super::theme::label;
use super::theme::muted;
use super::theme::primary;
use super::views::area;
use crate::preview::Camera;
use crate::preview::Samples;
use crate::preview::Shading;
use crate::preview::TextureFilter;
use crate::sdk::JobSnapshot;
use crate::sdk::ModelProfile;
use crate::studio::Action;
use crate::studio::Page;
use crate::studio::Snapshot;
use eframe::egui::Align;
use eframe::egui::Align2;
use eframe::egui::Color32;
use eframe::egui::ComboBox;
use eframe::egui::Layout;
use eframe::egui::PointerButton;
use eframe::egui::Pos2;
use eframe::egui::Rect;
use eframe::egui::Sense;
use eframe::egui::Stroke;
use eframe::egui::StrokeKind;
use eframe::egui::Ui;
use eframe::egui::Vec2;
use eframe::egui::{self};

fn backdrop(ui: &Ui, rect: Rect) {
    let paint = ui.painter_at(rect);
    paint.rect_filled(rect, 10, Color32::from_rgb(25, 31, 42));
    let center = rect.center();
    let horizon = rect.top() + rect.height() * 0.58;
    let w = rect.width();
    // Keep perspective lines inside the rounded lower corners.
    let floor = ui.painter_at(rect.shrink2(Vec2::new(1., 8.)));
    for i in -18_i16..=18 {
        let x = f32::from(i) * w / 16.;
        floor.line_segment(
            [
                Pos2::new(center.x + x * 0.28, horizon),
                Pos2::new(center.x + x, rect.bottom()),
            ],
            Stroke::new(0.7, Color32::from_rgb(36, 44, 57)),
        );
    }
    for i in 0_i16..=12 {
        let t = f32::from(i) / 12.;
        let y = horizon + (rect.bottom() - horizon) * (t * 0.45 + t * t * 0.55);
        floor.hline(
            rect.x_range(),
            y,
            Stroke::new(0.7, Color32::from_rgb(36, 44, 57)),
        );
    }
    paint.rect_stroke(rect, 10, Stroke::new(1., LINE), StrokeKind::Inside);
}
fn axes(ui: &Ui, anchor: Pos2, cam: Camera) {
    let (s, c) = cam.yaw.to_radians().sin_cos();
    let (sp, cp) = cam.pitch.to_radians().sin_cos();
    for (text, axis, color) in [
        ("X", Vec2::new(c, s * sp), ERR),
        ("Y", Vec2::new(0., -cp), MINT),
        ("Z", Vec2::new(-s, c * sp), Color32::from_rgb(121, 170, 253)),
    ] {
        let end = anchor + axis * 23.;
        ui.painter()
            .line_segment([anchor, end], Stroke::new(1.5, color));
        ui.painter().circle_filled(end, 2.5, color);
        label(
            ui,
            end + axis.normalized() * 10.,
            Align2::CENTER_CENTER,
            text,
            11.,
            color,
        );
    }
    ui.painter().circle_filled(anchor, 3., TEXT);
}

fn toolbar(ui: &mut Ui, rect: Rect, camera: Camera, volume: bool) -> Camera {
    let mut view = camera;
    let mut toolbar = area(
        ui,
        "view-tools",
        Rect::from_min_size(
            rect.min + Vec2::new(12., 8.),
            Vec2::new(rect.width() - 24., 34.),
        ),
        true,
    );
    let labels = [
        (Shading::Studio, "Studio"),
        (Shading::Diffuse, "Diffuse"),
        (
            Shading::Albedo,
            if volume { "Grid tint" } else { "Base color" },
        ),
        (Shading::Clay, "Clay"),
        (Shading::Normals, "Normals"),
        (Shading::Wireframe, "Wireframe"),
    ];
    let selected = labels
        .iter()
        .find(|x| x.0 == camera.shading)
        .map_or("Studio", |x| x.1);
    ComboBox::from_id_salt("shading")
        .width(115.)
        .selected_text(selected)
        .show_ui(&mut toolbar, |ui| {
            for (v, s) in labels {
                ui.selectable_value(&mut view.shading, v, s);
            }
            if rect.width() < 595. {
                ui.separator();
                ui.label("Samples per pixel");
                ui.selectable_value(&mut view.samples, Samples::One, "One");
                ui.selectable_value(&mut view.samples, Samples::Four, "Four · antialias");
            }
            if !volume && rect.width() < 508. {
                ui.separator();
                ui.label("Texture filter");
                ui.selectable_value(&mut view.texture_filter, TextureFilter::Nearest, "Nearest");
                ui.selectable_value(
                    &mut view.texture_filter,
                    TextureFilter::Bilinear,
                    "Bilinear",
                );
            }
        });
    if !volume && rect.width() >= 508. {
        let active = view.texture_filter == TextureFilter::Bilinear;
        if button(&mut toolbar, "Bilinear", active)
            .on_hover_text("Blend the four nearest texture samples in linear light")
            .clicked()
        {
            view.texture_filter = if active {
                TextureFilter::Nearest
            } else {
                TextureFilter::Bilinear
            };
        }
    }
    if rect.width() >= 595. {
        let active = view.samples == Samples::Four;
        if button(&mut toolbar, "4× AA", active)
            .on_hover_text("Shade four samples per pixel to smooth edges")
            .clicked()
        {
            view.samples = if active { Samples::One } else { Samples::Four };
        }
    }
    toolbar.with_layout(Layout::right_to_left(Align::Center), |ui| {
        if button(ui, "Fit", false).clicked() {
            view = Camera {
                shading: view.shading,
                texture_filter: view.texture_filter,
                samples: view.samples,
                ..Camera::default()
            };
        }
        for (text, yaw) in [("Rear", 180.), ("Side", 90.), ("Front", 0.)] {
            if button(ui, text, (view.yaw - yaw).abs() < 0.01).clicked() {
                view.yaw = yaw;
                view.pitch = 14.;
            }
        }
    });

    view
}
fn welcome_mark(ui: &Ui, r: Rect) {
    let p = ui.painter_at(r);
    let c = r.center();
    let center = c - Vec2::new(0., 51.);
    let pts = [
        (0., -40.),
        (-42., -18.),
        (42., -18.),
        (0., 4.),
        (-42., 25.),
        (42., 25.),
        (0., 47.),
    ]
    .map(|(x, y)| center + Vec2::new(x, y));
    for (a, b) in [
        (0, 1),
        (0, 2),
        (1, 3),
        (3, 2),
        (1, 4),
        (4, 6),
        (6, 5),
        (5, 2),
        (3, 6),
        (1, 2),
        (1, 6),
        (2, 6),
    ] {
        p.line_segment(
            [pts[a], pts[b]],
            Stroke::new(
                1.5,
                if a == 1 && b == 2 || b == 6 && (a == 1 || a == 2) {
                    DARK_MINT
                } else {
                    MINT
                },
            ),
        );
    }
}
fn welcome_image(ui: &mut Ui, r: Rect, images: &Images) -> f32 {
    if let Some(texture) = images.conditioning.as_ref().or(images.input.as_ref()) {
        let picture = Rect::from_min_max(r.min + Vec2::new(14., 12.), r.max - Vec2::new(14., 122.));
        if picture.is_positive() {
            fit(texture, ui, picture);
        }
        r.height() * 0.5 - 77.
    } else if r.height() > 260. {
        welcome_mark(ui, r);
        48.
    } else {
        0.
    }
}

fn welcome(ui: &mut Ui, r: Rect, images: &Images, state: &Snapshot, commands: &mut Vec<Command>) {
    let ready = state.generation_ready();
    let tab = state.studio.current();
    let kandinsky = tab.settings.profile == ModelProfile::Kandinsky3d;
    let preparing = kandinsky && !ready && tab.prepared.is_none();
    let settings_ok = state.settings_issue().is_none();
    let c = r.center();
    let offset = welcome_image(ui, r, images);
    let (title, help) = if kandinsky && images.input.is_some() && tab.prepared.is_some() {
        (
            "Conditioning canvas",
            "Kandinsky3D · 1,024 × 1,024 on white",
        )
    } else if images.input.is_some() {
        let help = if !settings_ok {
            "Check the generation settings."
        } else if ready && kandinsky {
            if tab.settings.kandinsky.textured() {
                "Generate geometry and six-view PBR textures."
            } else {
                "Generate untextured geometry with Kandinsky3D."
            }
        } else if ready {
            "Adjust the settings or generate a mesh."
        } else {
            "Choose a generation worker in Setup."
        };
        ("Source preview", help)
    } else {
        (
            "Start with a single image",
            "Choose a transparent PNG or inspect an existing GLB.",
        )
    };
    label(
        ui,
        c + Vec2::new(0., offset - 20.),
        Align2::CENTER_CENTER,
        title,
        21.,
        TEXT,
    );
    label(
        ui,
        c + Vec2::new(0., offset + 6.),
        Align2::CENTER_CENTER,
        help,
        13.,
        MUTED,
    );
    let mut row = area(
        ui,
        "open",
        Rect::from_center_size(
            c + Vec2::new(0., offset + 48.),
            Vec2::new(if images.input.is_none() { 286. } else { 206. }, 40.),
        ),
        true,
    );
    if primary(
        &mut row,
        if images.input.is_some() {
            if preparing {
                "Prepare"
            } else if ready {
                "Generate"
            } else {
                "Setup"
            }
        } else {
            "Choose PNG"
        },
        114.,
        images.input.is_none() || settings_ok,
    )
    .clicked()
    {
        commands.push(if images.input.is_some() {
            Command::Edit(if preparing {
                Action::Prepare
            } else if ready {
                Action::Generate
            } else {
                Action::Navigate(Page::Setup)
            })
        } else {
            Command::Pick(Picker::Image)
        });
    }
    if row.button("Open GLB").clicked() {
        commands.push(Command::Pick(Picker::Glb));
    }
    if images.input.is_none()
        && row
            .button("Example")
            .on_hover_text("Open the synthetic tea caddy")
            .clicked()
    {
        commands.push(Command::Edit(Action::Demo));
    }
}
fn readout(ui: &Ui, rect: Rect, frame: &Frame, camera: Camera) {
    let bottom = rect.left_bottom() + Vec2::new(15., -18.);
    if let Some(grid) = &frame.window.volume {
        label(
            ui,
            bottom,
            Align2::LEFT_CENTER,
            format!(
                "Occupancy {}³   ·   {} cells",
                grid.side,
                count(grid.occupied)
            ),
            12.,
            MINT,
        );
    } else if let Some(info) = &frame.window.inspection {
        let status = if info.review.is_empty() {
            if info.overlaps.is_some() {
                "No flags".to_owned()
            } else {
                "Basic pass".to_owned()
            }
        } else if info.review.len() == 1 {
            "1 warning".to_owned()
        } else {
            format!("{} warnings", info.review.len())
        };
        label(
            ui,
            bottom,
            Align2::LEFT_CENTER,
            status,
            12.,
            if info.review.is_empty() { MINT } else { WARN },
        );
        if rect.width() >= 500. {
            label(
                ui,
                bottom + Vec2::new(105., 0.),
                Align2::LEFT_CENTER,
                if info.embedded_maps.is_empty() {
                    format!(
                        "{} vertices   ·   Geometry only",
                        super::theme::count(info.vertices)
                    )
                } else {
                    format!(
                        "{} vertices   ·   {} px maps",
                        super::theme::count(info.vertices),
                        super::theme::count(info.texture_size[0] as usize)
                    )
                },
                12.,
                MUTED,
            );
        }
    }
    label(
        ui,
        rect.right_bottom() - Vec2::new(15., 18.),
        Align2::RIGHT_CENTER,
        format!(
            "{:.0}°  /  {:.0}°     {:.0}%",
            camera.yaw,
            camera.pitch,
            camera.zoom * 100.
        ),
        12.,
        MUTED,
    );
}
fn missing_grid(ui: &Ui, r: Rect) {
    label(
        ui,
        r.center() - Vec2::new(0., 14.),
        Align2::CENTER_CENTER,
        "No occupancy grid",
        19.,
        TEXT,
    );
    label(
        ui,
        r.center() + Vec2::new(0., 14.),
        Align2::CENTER_CENTER,
        "Native jobs publish a grid after structure decoding.",
        13.,
        MUTED,
    );
}
fn terminal_job(ui: &mut Ui, rect: Rect, job: &JobSnapshot, commands: &mut Vec<Command>) {
    if let Some(issue) = job.error.as_ref().and_then(|error| error.grid_limit) {
        super::grid_limit::draw(ui, rect, issue, job.volume.is_some(), commands);
        return;
    }
    let size = Vec2::new(
        (rect.width() - 32.).min(476.),
        (rect.height() - 16.).min(144.),
    );
    let body = Rect::from_center_size(rect.center(), size);
    let mut panel = area(ui, "terminal-job", body, false);
    egui::ScrollArea::vertical().show(&mut panel, |ui| {
        ui.vertical_centered(|ui| {
            ui.heading(job.state.name());
            if !job.stage.eq_ignore_ascii_case(job.state.name()) {
                ui.colored_label(MINT, &job.stage);
            }
            if let Some(error) = &job.error {
                ui.add(egui::Label::new(muted(&error.message)).wrap());
            }
        });
    });
}

pub(super) fn draw(
    ui: &mut Ui,
    rect: Rect,
    frame: &Frame,
    images: &Images,
    camera: Camera,
    commands: &mut Vec<Command>,
) {
    backdrop(ui, rect);
    let mut view = camera;
    let tab = frame.window.state.studio.current();
    let compare = tab.page == Page::Compare;
    let r = Rect::from_min_max(
        rect.min + Vec2::new(7., 43.),
        rect.max - Vec2::new(7., if compare { 44. } else { 32. }),
    );
    let job = tab
        .resource
        .job
        .as_ref()
        .and_then(|id| frame.window.state.jobs.iter().find(|j| j.id == *id));
    if let Some(texture) = &images.model {
        view = toolbar(ui, rect, camera, tab.page == Page::Volume);
        let interaction = ui.interact(r, ui.id().with("mesh-orbit"), Sense::click_and_drag());
        let handled = if compare {
            super::comparison::paint(ui, r, frame, images, commands)
        } else {
            fit(texture, ui, r);
            false
        };
        if !handled && (interaction.hovered() || interaction.dragged()) {
            let delta = interaction.drag_delta();
            if interaction.dragged_by(PointerButton::Secondary)
                || interaction.dragged_by(PointerButton::Middle)
            {
                view.pan_x += delta.x / r.width().min(r.height());
                view.pan_y += delta.y / r.width().min(r.height());
            } else if interaction.dragged_by(PointerButton::Primary) {
                view.orbit(delta.x, delta.y);
            }
            if interaction.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                view.zoom = (view.zoom * (scroll * 0.003).exp()).clamp(0.05, 32.);
            }
            if interaction.double_clicked() {
                view = Camera {
                    shading: view.shading,
                    texture_filter: view.texture_filter,
                    samples: view.samples,
                    ..Camera::default()
                };
            }
            interaction.on_hover_cursor(egui::CursorIcon::Grab);
        }
        if r.height() > 260. {
            axes(ui, r.left_bottom() + Vec2::new(46., -41.), camera);
        }
    } else if tab.page == Page::Volume {
        missing_grid(ui, r);
    } else if let Some(pending) = job.filter(|j| !j.state.terminal()) {
        job_progress::draw(ui, rect, pending, commands);
    } else if let Some(job) = job {
        terminal_job(ui, rect, job, commands);
    } else {
        welcome(ui, rect.shrink(8.), images, &frame.window.state, commands);
    }
    if images.model.is_some() {
        if compare {
            super::comparison::controls(ui, rect, frame, commands);
        } else {
            readout(ui, rect, frame, camera);
        }
    }
    if camera != view {
        commands.push(Command::Edit(Action::Camera(view)));
    }
}
