use eframe::egui::Align2;
use eframe::egui::Color32;
use eframe::egui::Context;
use eframe::egui::FontId;
use eframe::egui::Pos2;
use eframe::egui::Rect;
use eframe::egui::Response;
use eframe::egui::RichText;
use eframe::egui::Sense;
use eframe::egui::Stroke;
use eframe::egui::TextStyle;
use eframe::egui::Ui;
use eframe::egui::Vec2;
use eframe::egui::{self};
use egui::style::ScrollStyle;
pub(super) const BG: Color32 = Color32::from_rgb(16, 19, 26);
pub(super) const PANEL: Color32 = Color32::from_rgb(23, 28, 37);
pub(super) const CARD: Color32 = Color32::from_rgb(31, 38, 50);
pub(super) const LINE: Color32 = Color32::from_rgb(48, 57, 71);
pub(super) const TEXT: Color32 = Color32::from_rgb(231, 237, 244);
pub(super) const MUTED: Color32 = Color32::from_rgb(155, 170, 190);
pub(super) const MINT: Color32 = Color32::from_rgb(103, 224, 191);
pub(super) const DARK_MINT: Color32 = Color32::from_rgb(31, 65, 65);
pub(super) const WARN: Color32 = Color32::from_rgb(255, 190, 108);
pub(super) const ERR: Color32 = Color32::from_rgb(255, 138, 138);

pub(super) fn configure(ctx: &Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.global_style_mut(|style| {
        style.visuals.panel_fill = BG;
        style.visuals.window_fill = PANEL;
        style.visuals.faint_bg_color = CARD;
        style.visuals.extreme_bg_color = BG;
        style.visuals.selection.bg_fill = DARK_MINT;
        style.visuals.selection.stroke = Stroke::new(1., MINT);
        style.visuals.widgets.noninteractive.fg_stroke = Stroke::new(1., TEXT);
        style.visuals.widgets.inactive.bg_fill = CARD;
        style.visuals.widgets.inactive.weak_bg_fill = CARD;
        style.visuals.widgets.inactive.fg_stroke = Stroke::new(1., TEXT);
        style.visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(49, 62, 78);
        style.visuals.widgets.hovered.bg_stroke = Stroke::new(1., MINT);
        style.visuals.widgets.active.bg_fill = DARK_MINT;
        style.visuals.widgets.active.weak_bg_fill = DARK_MINT;
        style.visuals.widgets.noninteractive.bg_stroke = Stroke::new(1., LINE);
        style.visuals.text_cursor.blink = false;
        style.spacing.item_spacing = Vec2::new(7., 7.);
        style.spacing.button_padding = Vec2::new(10., 6.);
        style.spacing.scroll = ScrollStyle::solid();
        style.spacing.scroll.dormant_handle_opacity = 1.;
        style.spacing.scroll.foreground_color = true;
        style.spacing.scroll.bar_width = 5.;
        style.spacing.interact_size = Vec2::new(36., 28.);
        style
            .text_styles
            .insert(TextStyle::Body, FontId::proportional(14.));
        style
            .text_styles
            .insert(TextStyle::Button, FontId::proportional(14.));
        style
            .text_styles
            .insert(TextStyle::Small, FontId::proportional(12.));
        style.visuals.hyperlink_color = MINT;
    });
}
pub(super) fn button(ui: &mut Ui, label: &str, selected: bool) -> Response {
    let text = RichText::new(label)
        .color(if selected { MINT } else { TEXT })
        .size(13.);
    ui.add(
        egui::Button::new(text)
            .fill(if selected {
                DARK_MINT
            } else {
                Color32::TRANSPARENT
            })
            .corner_radius(6),
    )
}
pub(super) fn primary(ui: &mut Ui, label: &str, width: f32, enabled: bool) -> Response {
    let text = RichText::new(label)
        .color(if enabled { BG } else { MUTED })
        .strong();
    let widget = egui::Button::new(text)
        .fill(if enabled { MINT } else { CARD })
        .corner_radius(7);
    ui.allocate_ui_with_layout(
        Vec2::new(width, 34.),
        egui::Layout::centered_and_justified(ui.layout().main_dir()),
        |ui| ui.add_enabled(enabled, widget),
    )
    .inner
}
pub(super) fn nav_arrow(ui: &mut Ui, forward: bool, enabled: bool) -> Response {
    let name = if forward { "Forward" } else { "Back" };
    let response = ui
        .add_enabled(
            enabled,
            egui::Button::new("")
                .frame(false)
                .min_size(Vec2::new(23., 22.)),
        )
        .on_hover_text(name);
    let center = response.rect.center();
    let sign = if forward { 1. } else { -1. };
    let stroke = Stroke::new(
        1.6,
        if !enabled {
            LINE
        } else if response.hovered() {
            MINT
        } else {
            MUTED
        },
    );
    let end = center + Vec2::new(sign * 5., 0.);
    ui.painter()
        .line_segment([center - Vec2::new(sign * 5., 0.), end], stroke);
    for dy in [-5., 5.] {
        ui.painter()
            .line_segment([end, end + Vec2::new(-5. * sign, dy)], stroke);
    }
    response
}

pub(super) fn caption(ui: &mut Ui, label: &str) {
    ui.label(RichText::new(label).size(11.5).color(MUTED).strong());
}
pub(super) fn muted(text: impl Into<String>) -> RichText {
    RichText::new(text).size(13.).color(MUTED)
}
pub(super) fn short(ui: &mut Ui, label: &str) {
    ui.add(egui::Label::new(RichText::new(label).size(13.).color(TEXT)).truncate())
        .on_hover_text(label);
}

pub(super) fn logo(ui: &mut Ui) {
    let (r, _) = ui.allocate_exact_size(Vec2::splat(28.), Sense::hover());
    let p = ui.painter();
    let c = r.center();
    let corners = super::mark::CORNERS.map(|(x, y)| c + Vec2::new(x, y));
    for (a, b) in super::mark::EDGES {
        p.line_segment([corners[a], corners[b]], Stroke::new(1.65, MINT));
    }
}
pub(super) fn fit(texture: &egui::TextureHandle, ui: &Ui, area: Rect) {
    let size = texture.size_vec2();
    let scale = (area.width() / size.x).min(area.height() / size.y);
    ui.painter().image(
        texture.id(),
        Rect::from_center_size(area.center(), size * scale),
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1., 1.)),
        Color32::WHITE,
    );
}
pub(super) fn label(
    ui: &Ui,
    at: Pos2,
    anchor: Align2,
    text: impl ToString,
    size: f32,
    color: Color32,
) {
    ui.painter()
        .text(at, anchor, text, FontId::proportional(size), color);
}

/// Group complete decimal counts without rounding or changing raw SDK values.
pub(super) fn count(value: impl ToString + Copy) -> String {
    let mut digits = value.to_string();
    for at in (1..digits.len()).rev().skip(2).step_by(3) {
        digits.insert(at, ',');
    }
    digits
}

#[cfg(test)]
mod count_tests {
    use super::count;
    #[test]
    fn grouped_counts_retain_every_digit() {
        assert_eq!(count(0), "0");
        assert_eq!(count(999), "999");
        assert_eq!(count(1_000), "1,000");
        assert_eq!(count(20_000), "20,000");
        assert_eq!(count(1_024_500), "1,024,500");
    }
}
