use super::command::Command;
use super::frame::Frame;
use super::images::Images;
use super::job_progress::elapsed;
use super::picker::Picker;
use super::theme::BG;
use super::theme::LINE;
use super::theme::MINT;
use super::theme::MUTED;
use super::theme::PANEL;
use super::theme::TEXT;
use super::theme::WARN;
use super::theme::button;
use super::theme::caption;
use super::theme::fit;
use super::theme::label;
use super::theme::muted;
use super::theme::primary;
use super::theme::short;
use super::views::area;
use crate::sdk::Backend;
use crate::sdk::Exporter;
use crate::sdk::Preset;
use crate::sdk::Settings;
use crate::sdk::Variant;
use crate::studio::Action;
use crate::studio::Page;
use crate::studio::Tab;
use eframe::egui::Align;
use eframe::egui::ComboBox;
use eframe::egui::DragValue;
use eframe::egui::Layout;
use eframe::egui::Rect;
use eframe::egui::RichText;
use eframe::egui::ScrollArea;
use eframe::egui::Stroke;
use eframe::egui::StrokeKind;
use eframe::egui::Ui;
use eframe::egui::Vec2;
use eframe::egui::{self};

fn field<T: Copy + PartialEq>(ui: &mut Ui, name: &str, selected: &mut T, values: &[(T, &str)]) {
    ui.horizontal(|ui| {
        ui.add_sized([75., 26.], egui::Label::new(muted(name)).halign(Align::Min));
        let text = values
            .iter()
            .find_map(|(v, t)| (*v == *selected).then_some(*t))
            .unwrap_or("Custom");
        ComboBox::from_id_salt(name)
            .width(ui.available_width() - 2.)
            .selected_text(text)
            .show_ui(ui, |ui| {
                for &(v, label) in values {
                    ui.selectable_value(selected, v, label);
                }
            });
    });
}

fn source(
    ui: &mut Ui,
    rect: Rect,
    available: f32,
    images: &Images,
    tab: &Tab,
    out: &mut Vec<Command>,
) {
    ui.horizontal(|ui| {
        caption(ui, "SOURCE IMAGE");
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if button(
                ui,
                if images.input.is_some() {
                    "Change"
                } else {
                    "Choose PNG"
                },
                false,
            )
            .clicked()
            {
                out.push(Command::Pick(Picker::Image));
            }
        });
    });
    let h = if available < 350. {
        if available > 220. { 80. } else { 74. }
    } else {
        let mut reserve = 416.;
        if tab.output.is_some() {
            reserve += 26.;
        }
        if tab.settings.exporter == Exporter::Voyager {
            reserve += 38.;
        }
        (rect.height() * 0.215)
            .min(available - reserve)
            .clamp(85., 172.)
    };
    let (card, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), h), egui::Sense::click());
    let p = ui.painter();
    p.rect_filled(card, 8, BG);
    p.rect_stroke(
        card,
        8,
        Stroke::new(1., if response.hovered() { MINT } else { LINE }),
        StrokeKind::Inside,
    );
    if let Some(input) = &images.input {
        fit(input, ui, card.shrink(7.));
    } else {
        label(
            ui,
            card.center() - Vec2::new(0., 12.),
            egui::Align2::CENTER_CENTER,
            "Drop a PNG here",
            15.,
            TEXT,
        );
        label(
            ui,
            card.center() + Vec2::new(0., 12.),
            egui::Align2::CENTER_CENTER,
            "One object on transparency",
            12.,
            MUTED,
        );
    }
    if response.clicked() {
        out.push(Command::Pick(Picker::Image));
    }
    if let Some(path) = &tab.resource.image {
        let name = if tab.resource.job.is_some() {
            "Retained input".into()
        } else {
            path.file_name().unwrap_or_default().to_string_lossy()
        };
        short(ui, &name);
    }
    ui.add_space(3.);
    ui.separator();
}
fn exporter_field(ui: &mut Ui, settings: &mut Settings, backend: Option<Backend>) {
    if backend.is_some_and(Backend::native) {
        ui.horizontal(|ui| {
            ui.add_sized(
                [75., 26.],
                egui::Label::new(muted("Exporter")).halign(Align::Min),
            );
            ui.colored_label(MINT, "Rust  ·  CPU");
        });
    } else {
        let options = [
            (Exporter::Hybrid, "Hybrid"),
            (Exporter::Native, "Native"),
            (Exporter::Voyager, "Voyager"),
            (Exporter::Rust, "Rust · CPU"),
        ];
        let choices = if backend == Some(Backend::Reference) {
            &options[..3]
        } else {
            &options[..]
        };
        field(ui, "Exporter", &mut settings.exporter, choices);
    }
}

fn generation(ui: &mut Ui, settings: &mut Settings, backend: Option<Backend>) {
    caption(ui, "GENERATION");
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.;

        for (preset, label) in [
            (Preset::Iterate, "Iterate"),
            (Preset::Detail, "Detail"),
            (Preset::Preview, "Preview"),
        ] {
            let candidate = preset.apply(*settings);
            if button(ui, label, *settings == candidate).clicked() {
                *settings = candidate;
            }
        }
    });
    field(
        ui,
        "Weights",
        &mut settings.variant,
        &[(Variant::Turbo, "Turbo"), (Variant::Stock, "Stock")],
    );
    if backend.is_some_and(Backend::cuda) && settings.variant != Variant::Turbo {
        ui.colored_label(WARN, "CUDA requires Turbo");
    }
    exporter_field(ui, settings, backend);
    ui.horizontal(|ui| {
        ui.add_sized(
            [75., 26.],
            egui::Label::new(muted("Seed")).halign(Align::Min),
        );
        ui.add(
            DragValue::new(&mut settings.seed)
                .range(0..=i32::MAX)
                .speed(1.),
        );
        if ui.small_button("Next").clicked() {
            settings.advance_seed();
        }
    });
    ui.horizontal(|ui| {
        ui.add_sized(
            [75., 26.],
            egui::Label::new(muted("Triangles")).halign(Align::Min),
        );
        ui.add(
            DragValue::new(&mut settings.triangles)
                .range(if settings.exporter == Exporter::Rust {
                    4..=(settings.texture / 2).pow(2).min(400_000)
                } else {
                    1..=2_147_483_647
                })
                .speed(100.),
        );
    });
    field(
        ui,
        "Remesh",
        &mut settings.remesh,
        &[(64, "64"), (128, "128"), (256, "256"), (512, "512")],
    );
    field(
        ui,
        "Texture",
        &mut settings.texture,
        &[
            (512, "512 px"),
            (1024, "1,024 px"),
            (2048, "2,048 px"),
            (4096, "4,096 px"),
        ],
    );
    if settings.exporter == Exporter::Rust {
        settings.triangles = settings
            .triangles
            .clamp(4, (settings.texture / 2).pow(2).min(400_000));
    }
    ui.label(muted("Shape cascade    512 to 1,024"));
    if settings.exporter == Exporter::Voyager {
        ui.label(
            RichText::new("Preview exporter. Check for holes and inward shells.")
                .size(12.)
                .color(WARN),
        );
    }
}
fn output(ui: &mut Ui, tab: &Tab, out: &mut Vec<Command>) {
    ui.separator();
    ui.horizontal(|ui| {
        caption(ui, "OUTPUT");
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if button(ui, "Choose folder", false).clicked() {
                out.push(Command::Pick(Picker::Folder));
            }
        });
    });
    if let Some(folder) = &tab.output {
        short(ui, &folder.display().to_string());
        if ui.small_button("Use internal storage").clicked() {
            out.push(Command::Edit(Action::ClearFolder));
        }
    } else {
        ui.label(muted("Internal storage"));
    }
}
pub(super) fn draw(
    ui: &mut Ui,
    rect: Rect,
    frame: &Frame,
    images: &Images,
    out: &mut Vec<Command>,
) {
    ui.painter().rect_filled(rect, 0, PANEL);
    let mut sidebar = area(ui, "controls", rect.shrink2(Vec2::new(15., 12.)), false);
    let state = &frame.window.state;
    let tab = state.studio.current();
    let ready = state.generation_ready();
    let job = tab
        .resource
        .job
        .as_ref()
        .and_then(|id| state.jobs.iter().find(|j| j.id == *id))
        .filter(|j| !j.state.terminal());
    let baseline = if state.worker.running {
        tab.settings.for_backend(state.worker.backend)
    } else {
        tab.settings
    };
    let mut settings = baseline;
    let footer = if job.is_some() { 94. } else { 48. };
    let available = (sidebar.available_height() - footer).max(50.);
    ScrollArea::vertical()
        .min_scrolled_height(50.)
        .max_height(available)
        .auto_shrink([false, false])
        .id_salt("control-scroll")
        .show(&mut sidebar, |ui| {
            ui.spacing_mut().item_spacing.y = 6.;

            source(ui, rect, available, images, tab, out);
            generation(
                ui,
                &mut settings,
                state.worker.running.then_some(state.worker.backend),
            );
            output(ui, tab, out);
        });
    if settings != baseline {
        out.push(Command::Edit(Action::Settings(settings)));
    }
    sidebar.add_space(3.);
    let width = sidebar.available_width();
    if let Some(job) = job {
        short(
            &mut sidebar,
            &format!("{}   ·   {}", job.stage, elapsed(job.elapsed_ms)),
        );
        short(
            &mut sidebar,
            &job.stage_progress.as_ref().unwrap_or(&job.progress).label(),
        );
        if primary(&mut sidebar, "Cancel job", width, true).clicked() {
            out.push(Command::Edit(Action::Cancel(job.id.clone())));
        }
    } else if !ready {
        if primary(
            &mut sidebar,
            if state.worker.running {
                "Worker settings"
            } else {
                "Set up generation"
            },
            width,
            true,
        )
        .clicked()
        {
            out.push(Command::Edit(Action::Navigate(Page::Setup)));
        }
    } else if primary(
        &mut sidebar,
        match state.worker.backend {
            Backend::NativeCpu => "Generate on CPU",
            Backend::NativeCuda => "Generate with CUDA",
            Backend::NativeCudaFull => "Generate · Full CUDA",
            _ => "Generate mesh",
        },
        width,
        tab.resource.image.is_some() && state.settings_issue().is_none(),
    )
    .clicked()
    {
        out.push(Command::Edit(Action::Generate));
    }
}
