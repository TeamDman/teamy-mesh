//! Render only observed counts. The input can be fully read long before the
//! current model step finishes, so the two meters never share a denominator.
use super::command::Command;
use super::theme::CARD;
use super::theme::LINE;
use super::theme::MINT;
use super::theme::MUTED;
use super::theme::TEXT;
use super::theme::label;
use super::views::area;
use crate::sdk::JobCheckpoint;
use crate::sdk::JobSnapshot;
use crate::sdk::JobState;
use crate::sdk::KandinskyCheckpoint;
use crate::sdk::Progress;
use crate::studio::Action;
use eframe::egui::Align2;
use eframe::egui::Color32;
use eframe::egui::Rect;
use eframe::egui::RichText;
use eframe::egui::Stroke;
use eframe::egui::StrokeKind;
use eframe::egui::Ui;
use eframe::egui::Vec2;
use eframe::egui::{self};
use std::time::Duration;

pub(super) fn elapsed(ms: u64) -> String {
    let seconds = ms / 1000;
    format!(
        "{:02}:{:02}:{:02}",
        seconds / 3600,
        (seconds / 60) % 60,
        seconds % 60
    )
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Rates and the bounded physical meter are approximations of the separate integer counters"
)]
fn meter(ui: &Ui, space: Rect, name: &str, p: &Progress, bytes: bool) {
    let (done, total, rate, accent) = if bytes {
        (
            p.bytes_done,
            p.bytes_total,
            p.bytes_per_second,
            Color32::from_rgb(129, 174, 231),
        )
    } else {
        (p.items_done, p.items_total, p.items_per_second, MINT)
    };
    let units = |amount: u64| {
        if bytes {
            Progress::size(amount as f64)
        } else {
            amount.to_string()
        }
    };
    let of = total.map_or_else(String::new, |n| format!(" / {}", units(n)));
    // The provider also exposes whole-job average throughput. A completed
    // input no longer has a live transfer rate to display during sampling.
    let rate = rate.filter(|_| !(bytes && total == Some(done)));
    let speed = rate.map_or_else(String::new, |r| {
        if bytes {
            format!("   ·   {}/s", Progress::size(r))
        } else {
            format!("   ·   {}", Progress::item_speed(r))
        }
    });
    let label_width = |s: &str| {
        ui.painter()
            .layout_no_wrap(s.to_owned(), egui::FontId::proportional(12.), TEXT)
            .size()
            .x
    };
    let count = format!("{}{of}", units(done));
    let detailed = format!("{count}{speed}");
    let value = if label_width(name) + 12. + label_width(&detailed) <= space.width() {
        detailed
    } else {
        count
    };
    label(ui, space.left_top(), Align2::LEFT_TOP, name, 12., MUTED);
    label(ui, space.right_top(), Align2::RIGHT_TOP, value, 12., TEXT);
    if let Some(n) = total.filter(|&n| n != 0) {
        let mut track = Rect::from_min_size(
            space.left_bottom() - Vec2::new(0., 5.),
            Vec2::new(space.width(), 5.),
        );
        ui.painter().rect_filled(track, 3, LINE);
        let fill = (done.min(n) as f64 / n as f64) as f32;
        if fill > 0. {
            track.set_width(track.width() * fill);
            ui.painter().rect_filled(track, 3, accent);
        }
    }
}

pub(super) fn draw(ui: &mut Ui, rect: Rect, job: &JobSnapshot, commands: &mut Vec<Command>) {
    let size = Vec2::new(
        (rect.width() - 22.).min(514.),
        (rect.height() - 16.).min(212.),
    );
    let panel = Rect::from_center_size(rect.center(), size);
    ui.painter().rect_filled(panel, 12, CARD);
    ui.painter()
        .rect_stroke(panel, 12, Stroke::new(1., LINE), StrokeKind::Inside);
    let r = panel.shrink2(Vec2::new(18., if size.y < 190. { 9. } else { 16. }));
    label(
        ui,
        r.left_top(),
        Align2::LEFT_TOP,
        job.state.name(),
        13.,
        MINT,
    );
    label(
        ui,
        r.right_top(),
        Align2::RIGHT_TOP,
        format!("Elapsed   {}", elapsed(job.elapsed_ms)),
        13.,
        MUTED,
    );
    let band = |y: f32, h: f32| {
        Rect::from_min_size(r.left_top() + Vec2::new(0., y), Vec2::new(r.width(), h))
    };
    let mut phase = area(ui, "current-phase", band(18., 25.), true);
    phase
        .add(
            egui::Label::new(
                RichText::new(&job.stage)
                    .color(TEXT)
                    .size(if r.width() < 420. { 15. } else { 17. }),
            )
            .truncate(),
        )
        .on_hover_text(&job.stage);
    let step = job.stage_progress.as_ref();
    let work = step.unwrap_or(&job.progress);
    let tight = r.height() < 153.;
    let height = if tight { 21. } else { 25. };
    let y = if r.height() < 175. { 44. } else { 53. };
    meter(
        ui,
        band(y, height),
        if step.is_some() {
            "Stage items"
        } else {
            "Jobs"
        },
        work,
        false,
    );
    let bytes = step.filter(|p| p.bytes_total.is_some() || p.bytes_done > 0);
    if !tight || r.height() > 130. {
        meter(
            ui,
            band(y + height + if tight { 4. } else { 10. }, height),
            if bytes.is_some_and(|p| p.phase.starts_with("Kandinsky3D texture steps ")) {
                "GPU uploads"
            } else if bytes.is_some() {
                "Stage bytes"
            } else {
                "Input"
            },
            bytes.unwrap_or(&job.progress),
            true,
        );
    }
    if r.height() >= 164. {
        let checkpoint = step
            .and_then(|s| s.kandinsky_checkpoint)
            .map(KandinskyCheckpoint::label)
            .or_else(|| job.last_checkpoint.map(JobCheckpoint::label));
        if let Some(receipt) = checkpoint {
            let line = band(y + height * 2. + 16., 18.);
            let mut checkpoint_ui = area(ui, "last-checkpoint", line, true);
            checkpoint_ui
                .add(egui::Label::new(RichText::new(&receipt).size(12.).color(MUTED)).truncate())
                .on_hover_text(receipt);
        }
    }
    footer(ui, band(r.height() - 29., 29.), job, commands);
}

fn footer(ui: &mut Ui, row: Rect, job: &JobSnapshot, commands: &mut Vec<Command>) {
    let eta = job
        .stage_progress
        .as_ref()
        .and_then(|p| p.eta_seconds)
        .and_then(|s| Duration::try_from_secs_f64(s.round()).ok())
        .and_then(|d| u64::try_from(d.as_millis()).ok());
    let estimate = eta.map_or_else(
        || "Stage ETA unavailable".to_owned(),
        |ms| format!("Stage ETA   {}", elapsed(ms)),
    );
    label(
        ui,
        row.left_center(),
        Align2::LEFT_CENTER,
        estimate,
        12.,
        MUTED,
    );
    let mut buttons = area(
        ui,
        "job-buttons",
        Rect::from_min_size(row.right_top() - Vec2::new(112., 0.), Vec2::new(112., 29.)),
        true,
    );
    let cancelling = job.state == JobState::Cancelling;
    let title = if cancelling {
        "Cancelling"
    } else {
        "Cancel job"
    };
    if buttons
        .add_enabled(
            !cancelling,
            egui::Button::new(title).min_size(Vec2::new(110., 27.)),
        )
        .clicked()
    {
        commands.push(Command::Edit(Action::Cancel(job.id.clone())));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn elapsed_does_not_wrap_after_an_hour_or_day() {
        assert_eq!(elapsed(59999), "00:00:59");
        assert_eq!(elapsed(3_601_001), "01:00:01");
        assert_eq!(elapsed(90_187_000), "25:03:07");
    }
}
