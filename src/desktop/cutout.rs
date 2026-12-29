use super::command::Command;
use super::frame::Frame;
use super::images::Images;
use super::picker::Picker;
use super::theme::CARD;
use super::theme::MINT;
use super::theme::MUTED;
use super::theme::PANEL;
use super::theme::TEXT;
use super::theme::WARN;
use super::theme::button;
use super::theme::caption;
use super::theme::count;
use super::theme::fit;
use super::theme::label;
use super::theme::muted;
use super::theme::primary;
use super::views::area;
use crate::asset::ColorKey;
use crate::asset::Corner;
use crate::asset::CutoutReport;
use crate::studio::Action;
use crate::studio::CutoutChange;
use crate::studio::Page;
use eframe::egui::Align;
use eframe::egui::Align2;
use eframe::egui::Color32;
use eframe::egui::ComboBox;
use eframe::egui::DragValue;
use eframe::egui::Layout;
use eframe::egui::Pos2;
use eframe::egui::Rect;
use eframe::egui::ScrollArea;
use eframe::egui::Sense;
use eframe::egui::TextureHandle;
use eframe::egui::Ui;
use eframe::egui::Vec2;

pub(super) fn status(frame: &Frame) -> String {
    let tab = frame.window.state.studio.current();
    match &tab.cutout {
        None => "Choose a PNG or drop it here".to_owned(),
        Some(draft) if draft.report.usable => format!(
            "{} removed   ·   {} softened",
            count(draft.report.removed_pixels),
            count(draft.report.softened_pixels)
        ),
        Some(_) => "No subject. Lower tolerance or change corner.".to_owned(),
    }
}

fn checker(ui: &Ui, rect: Rect) {
    let p = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
    p.rect_filled(rect, 0, PANEL);
    let step = 16.;
    let mut row = 0_usize;
    let mut y = rect.top();
    while y < rect.bottom() {
        let mut x = rect.left() + if row.is_multiple_of(2) { step } else { 0. };
        while x < rect.right() {
            let tile = Rect::from_min_size(Pos2::new(x, y), Vec2::splat(step));
            p.rect_filled(tile, 0, CARD);
            x += 2. * step;
        }
        row += 1;
        y += step;
    }
}

fn preview(ui: &Ui, rect: Rect, image: Option<&TextureHandle>, result: bool) {
    let edge = rect.left_top() + Vec2::new(1., 10.);
    label(
        ui,
        edge,
        Align2::LEFT_CENTER,
        if result { "CUTOUT" } else { "ORIGINAL" },
        12.,
        if result { MINT } else { MUTED },
    );
    let mut canvas = rect;
    canvas.min.y += 24.;
    if !canvas.is_positive() {
        return;
    }
    if result {
        checker(ui, canvas);
    } else {
        ui.painter().rect_filled(canvas, 4, PANEL);
    }
    if let Some(texture) = image {
        fit(texture, ui, canvas.shrink(4.));
    }
}

fn corner(ui: &mut Ui, current: &mut Corner) {
    let labels = [
        (Corner::TopLeft, "Top left"),
        (Corner::TopRight, "Top right"),
        (Corner::BottomLeft, "Bottom left"),
        (Corner::BottomRight, "Bottom right"),
    ];
    let selected = labels
        .iter()
        .find_map(|(key, name)| (*key == *current).then_some(*name))
        .unwrap_or("Corner");
    ComboBox::from_id_salt("cutout-corner")
        .selected_text(selected)
        .width(126.)
        .show_ui(ui, |ui| {
            for (key, name) in labels {
                ui.selectable_value(current, key, name);
            }
        });
}

fn settings(ui: &mut Ui, key: &mut ColorKey, short: bool) {
    if short {
        corner(ui, &mut key.corner);
        ui.label(muted("Tolerance"));
        ui.add(DragValue::new(&mut key.tolerance).range(0..=255 - key.feather));
        ui.label(muted("Feather"));
        ui.add(DragValue::new(&mut key.feather).range(0..=255 - key.tolerance));
    } else {
        ui.label(muted("Sample corner"));
        corner(ui, &mut key.corner);
        ui.add_space(6.);
        ui.horizontal(|ui| {
            ui.label(muted("Tolerance"));
            ui.add(DragValue::new(&mut key.tolerance).range(0..=255 - key.feather));
        });
        ui.horizontal(|ui| {
            ui.label(muted("Feather"));
            ui.add(DragValue::new(&mut key.feather).range(0..=255 - key.tolerance));
        });
    }
}

fn details(ui: &mut Ui, rect: Rect, report: &CutoutReport, key: &mut ColorKey) {
    ui.painter().rect_filled(rect, 8, PANEL);
    let mut panel = area(ui, "cutout-tools", rect.shrink(15.), false);
    ScrollArea::vertical().id_salt("cutout-scroll").show(&mut panel, |ui| {
        ui.spacing_mut().item_spacing.y = 7.;
        caption(ui, "BACKGROUND");
        let [red,green,blue] = report.background;
        ui.horizontal(|ui| {
            let (swatch, _) = ui.allocate_exact_size(Vec2::splat(23.), Sense::hover());
            ui.painter().rect_filled(swatch, 5, Color32::from_rgb(red,green,blue));
            ui.label(format!("#{red:02X}{green:02X}{blue:02X}"));
        });
        settings(ui, key, false);
        ui.add_space(6.);
        ui.separator();
        let [w,h] = report.dimensions;
        ui.label(format!("{w} × {h} px"));
        ui.label(muted(format!("{} removed", count(report.removed_pixels))));
        ui.label(muted(format!("{} softened", count(report.softened_pixels))));
        if !report.usable {
            ui.colored_label(WARN, "No visible subject. Try a lower tolerance or another corner.");
        }
        ui.add_space(7.);
        ui.label(muted("Tolerance removes similar colors connected to the edges. Feather softens the transition. Drag a value or click to type."));
        ui.label(muted("Save creates a new transparent PNG and opens it as an input."));
    });
}

pub(super) fn draw(
    ui: &mut Ui,
    body: Rect,
    frame: &Frame,
    images: &Images,
    out: &mut Vec<Command>,
) {
    let tab = frame.window.state.studio.current();
    let draft = tab.cutout.as_ref();
    let mut space = body.shrink2(Vec2::new(12., 4.));
    let mut header = space;
    header.max.y = header.min.y + 38.;
    let compact = space.width() < 780.;
    let mut tools = area(ui, "cutout-header", header, true);
    if button(&mut tools, "Studio", false).clicked() {
        out.push(Command::Edit(Action::Navigate(Page::Viewport)));
    }
    if button(&mut tools, "Choose PNG", false).clicked() {
        out.push(Command::Pick(Picker::Cutout));
    }
    if draft.is_some() && button(&mut tools, "Clear", false).clicked() {
        out.push(Command::Edit(Action::Cutout(CutoutChange {
            clear: true,
            ..CutoutChange::default()
        })));
    }
    tools.with_layout(Layout::right_to_left(Align::Center), |ui| {
        let ready = draft.is_some_and(|d| d.report.usable) && images.model.is_some();
        if primary(ui, "Save as input", 119., ready).clicked() {
            out.push(Command::Pick(Picker::SaveCutout));
        }
        if !compact {
            ui.label(muted("Original stays unchanged"));
        }
    });
    space.min.y = header.bottom() + 6.;
    let Some(draft) = draft else {
        let center = space.center();
        label(
            ui,
            center - Vec2::new(0., 30.),
            Align2::CENTER_CENTER,
            "Cut out a solid background",
            21.,
            TEXT,
        );
        label(
            ui,
            center,
            Align2::CENTER_CENTER,
            "Choose a PNG with a plain background at the edges.",
            14.,
            MUTED,
        );
        label(
            ui,
            center + Vec2::new(0., 25.),
            Align2::CENTER_CENTER,
            "Preview the result before saving a new input.",
            14.,
            MUTED,
        );
        return;
    };
    let report = &draft.report;
    let mut key = report.settings;
    if compact {
        let mut controls = space;
        controls.min.y = controls.bottom() - 36.;
        let mut panel = area(ui, "cutout-row", controls, true);
        panel.spacing_mut().item_spacing.x = 7.;
        settings(&mut panel, &mut key, true);
        space.max.y = controls.top() - 4.;
    } else {
        let mut controls = space;
        controls.min.x = controls.right() - 237.;
        details(ui, controls, report, &mut key);
        space.max.x = controls.left() - 12.;
    }
    if key != report.settings {
        out.push(Command::Edit(Action::Cutout(CutoutChange {
            corner: Some(key.corner),
            tolerance: Some(key.tolerance),
            feather: Some(key.feather),
            ..CutoutChange::default()
        })));
    }
    let mut left = space;
    let mut right = space;
    left.max.x = space.center().x - 5.;
    right.min.x = space.center().x + 5.;
    preview(ui, left, images.input.as_ref(), false);
    preview(ui, right, images.model.as_ref(), true);
}
