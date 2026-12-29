use super::command::Command;
use super::picker::Picker;
use super::theme::CARD;
use super::theme::TEXT;
use super::theme::WARN;
use super::theme::button;
use super::theme::count;
use super::theme::muted;
use super::theme::primary;
use super::views::area;
use crate::model::Stage;
use crate::sdk::GridLimit;
use crate::studio::Action;
use crate::studio::Page;
use eframe::egui::Rect;
use eframe::egui::RichText;
use eframe::egui::ScrollArea;
use eframe::egui::Ui;
use eframe::egui::Vec2;

pub(super) fn draw(
    ui: &mut Ui,
    rect: Rect,
    issue: GridLimit,
    saved: bool,
    commands: &mut Vec<Command>,
) {
    let size = Vec2::new(
        (rect.width() - 22.).min(428.),
        (rect.height() - 16.).min(166.),
    );
    let card = Rect::from_center_size(rect.center(), size);
    ui.painter().rect_filled(card, 11, CARD);
    let mut body = area(ui, "grid-limit", card.shrink(14.), false);
    ScrollArea::vertical().show(&mut body, |ui| {
        let name = match issue.stage {
            Stage::Shape512 => "Coarse grid",
            Stage::Shape1024 => "Fine grid",
            Stage::Texture => "Texture grid",
            Stage::Structure => "Structure grid",
        };
        ui.label(
            RichText::new(format!("{name} exceeds the limit"))
                .size(18.)
                .color(WARN)
                .strong(),
        );
        ui.colored_label(
            TEXT,
            format!(
                "{} occupied cells  ·  {} allowed",
                count(issue.occupied),
                count(issue.limit)
            ),
        );
        ui.label(muted(
            "Check the cutout or try a different seed. The triangle budget only affects export.",
        ));
        ui.horizontal_wrapped(|ui| {
            if saved && primary(ui, "View grid", 94., true).clicked() {
                commands.push(Command::Edit(Action::Navigate(Page::Volume)));
            }
            if button(ui, "Change image", false).clicked() {
                commands.push(Command::Pick(Picker::Image));
            }
        });
    });
}
