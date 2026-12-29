//! Shared-camera inspection for two revision assets. Moving the divider only
//! changes clipping. Both full-resolution images stay in the texture cache.
use super::command::Command;
use super::frame::Frame;
use super::images::Images;
use super::picker::Picker;
use super::theme::MINT;
use super::theme::PANEL;
use super::theme::TEXT;
use super::theme::WARN;
use super::theme::fit;
use super::theme::label;
use super::theme::muted;
use super::views::area;
use crate::studio::Action;
use crate::studio::Compare;
use crate::studio::Comparison;
use eframe::egui::Align;
use eframe::egui::Align2;
use eframe::egui::Color32;
use eframe::egui::ComboBox;
use eframe::egui::CursorIcon;
use eframe::egui::Layout;
use eframe::egui::Pos2;
use eframe::egui::Rect;
use eframe::egui::RichText;
use eframe::egui::Sense;
use eframe::egui::Stroke;
use eframe::egui::Ui;
use eframe::egui::Vec2;
use eframe::egui::{self};

fn edit(change: Compare) -> Command {
    Command::Edit(Action::Compare(change))
}

fn short_name(name: &str) -> String {
    if name.chars().count() > 21 {
        format!("{}…", name.chars().take(19).collect::<String>())
    } else {
        name.to_owned()
    }
}

fn choose(ui: &mut Ui, frame: &Frame, commands: &mut Vec<Command>) {
    let state = &frame.window.state;
    let tab = state.studio.current();
    let mut choices = 0;
    for item in &state.studio.tabs {
        if let Some(path) = &item.resource.glb
            && item.id != tab.id
        {
            let text = format!(
                "Tab    {}   ·   {}",
                short_name(&item.resource.title()),
                item.id.chars().take(6).collect::<String>()
            );
            if ui
                .selectable_label(false, text)
                .on_hover_text(path.display().to_string())
                .clicked()
            {
                commands.push(edit(Compare {
                    tab: Some(item.id.clone()),
                    ..Compare::default()
                }));
            }
            choices += 1;
        }
    }
    for job in &state.jobs {
        if let Some(result) = &job.result
            && tab.resource.job.as_ref() != Some(&job.id)
        {
            let short = job.id.to_string().chars().take(7).collect::<String>();
            let text = format!(
                "Revision {short}   ·   {} triangles",
                super::theme::count(result.inspection.triangles)
            );
            if ui
                .selectable_label(false, text)
                .on_hover_text(job.id.to_string())
                .clicked()
            {
                commands.push(edit(Compare {
                    job: Some(job.id.clone()),
                    ..Compare::default()
                }));
            }
            choices += 1;
        }
    }
    if choices == 0 {
        ui.label(muted("Open another tab or choose a GLB."));
    }
}

pub(super) fn controls(ui: &mut Ui, rect: Rect, frame: &Frame, commands: &mut Vec<Command>) {
    let line = Rect::from_min_max(
        rect.left_bottom() + Vec2::new(11., -41.),
        rect.max - Vec2::new(11., 5.),
    );
    let mut row = area(ui, "comparison-tools", line, true);
    let compact = line.width() < 620.;
    row.spacing_mut().item_spacing.x = if compact { 4. } else { 7. };
    let peer = frame.window.state.studio.current().displayed_comparison();
    if row
        .button(if compact { "GLB" } else { "Choose B" })
        .on_hover_text("Choose a second GLB file")
        .clicked()
    {
        commands.push(Command::Pick(Picker::Compare));
    }
    ComboBox::from_id_salt("comparison-pick")
        .width(if compact { 91. } else { 118. })
        .selected_text(if compact {
            "Tab / job"
        } else {
            "Tabs and jobs"
        })
        .show_ui(&mut row, |ui| choose(ui, frame, commands));
    if peer.is_some()
        && row
            .button("Clear")
            .on_hover_text("Remove B and return to the primary viewport")
            .clicked()
    {
        commands.push(edit(Compare {
            clear: true,
            ..Compare::default()
        }));
    }
    row.with_layout(Layout::right_to_left(Align::Center), |ui| {
        if let Some(stats) = &frame.window.comparison {
            let iou = stats.silhouette_iou.map_or_else(|| "—".into(), |n| format!("{:.2}%", n * 100.));
            let mae = stats.mean_rgb_error.map_or_else(|| "—".into(), |n| format!("{n:.2}"));
            let title = if compact {
                format!("IoU {iou}   MAE {mae}")
            } else {
                format!("Silhouette {iou}    RGB error {mae} / 255")
            };
            ui.add(egui::Label::new(RichText::new(title).size(13.).color(TEXT)).truncate())
                .on_hover_text(format!("Silhouette intersection over union. Mean absolute RGB error over {} shared pixels. Both use each complete {} × {} view.", stats.shared_pixels, stats.width, stats.height));
        } else {
            ui.label(muted(if compact {"Choose a second model"} else {"Choose a second GLB or revision to compare"}));
        }
    });
}

fn percent(r: Rect, pointer: Pos2) -> u8 {
    let t = ((pointer.x - r.left()) / r.width()).clamp(0., 1.) * 100.;
    (0..=100u8).find(|&p| f32::from(p) + 0.5 > t).unwrap_or(100)
}

fn caption(ui: &Ui, rect: Rect, peer: &Comparison, frame: &Frame) {
    let current = &frame.window.state.studio.current().resource;
    let name = if let Some(id) = &peer.job {
        format!(
            "Revision {}",
            id.to_string().chars().take(7).collect::<String>()
        )
    } else {
        peer.path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    };
    let wide = rect.width() > 655.;
    let left = frame.window.inspection.as_ref().map_or(0, |i| i.triangles);
    for (side, point, align, color, triangles, title) in [
        (
            "A",
            rect.min + Vec2::new(10., 9.),
            Align2::LEFT_CENTER,
            MINT,
            left,
            current.title(),
        ),
        (
            "B",
            rect.right_top() + Vec2::new(-10., 9.),
            Align2::RIGHT_CENTER,
            WARN,
            peer.triangles,
            name,
        ),
    ] {
        let triangles = super::theme::count(triangles);
        let text = if wide {
            format!("{side}   {}  ·  {triangles} tris", short_name(&title))
        } else {
            format!("{side}  ·  {triangles} tris")
        };
        label(ui, point, align, text, 12., color);
    }
}

/// Return true while the divider has the pointer, excluding orbit and pan.
pub(super) fn paint(
    ui: &mut Ui,
    rect: Rect,
    frame: &Frame,
    images: &Images,
    commands: &mut Vec<Command>,
) -> bool {
    let Some(left) = &images.model else {
        return false;
    };
    let (Some(right), Some(peer)) = (
        &images.peer,
        frame.window.state.studio.current().displayed_comparison(),
    ) else {
        fit(left, ui, rect);
        return false;
    };
    let square =
        Rect::from_center_size(rect.center(), Vec2::splat(rect.height().min(rect.width())));
    let x_at = |split: u8| square.left() + square.width() * f32::from(split) / 100.;
    let handle = Rect::from_center_size(
        Pos2::new(x_at(peer.split), rect.center().y),
        Vec2::new(20., rect.height()),
    );
    let touch = ui
        .interact(
            handle,
            ui.id().with("compare-split"),
            Sense::click_and_drag(),
        )
        .on_hover_cursor(CursorIcon::ResizeHorizontal);
    let dragging = touch.dragged() || touch.drag_stopped();
    let mut split = peer.split;
    if touch.double_clicked() {
        split = 50;
    } else if dragging && let Some(pos) = ui.input(|i| i.pointer.latest_pos()) {
        split = percent(square, pos);
    }
    if (touch.double_clicked() || touch.drag_stopped()) && split != peer.split {
        commands.push(edit(Compare {
            split: Some(split),
            ..Compare::default()
        }));
    }
    let x = x_at(split);
    let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1., 1.));
    for (texture, clip) in [
        (
            left,
            Rect::from_min_max(square.min, Pos2::new(x, square.bottom())),
        ),
        (
            right,
            Rect::from_min_max(Pos2::new(x, square.top()), square.max),
        ),
    ] {
        if clip.is_positive() {
            ui.painter_at(clip)
                .image(texture.id(), square, uv, Color32::WHITE);
        }
    }
    let ink = if dragging || touch.hovered() {
        MINT
    } else {
        TEXT
    };
    let pen = ui.painter_at(rect);
    pen.vline(x, rect.y_range(), Stroke::new(1.25, ink));
    let center = Pos2::new(x, rect.bottom() - 15.);
    pen.circle_filled(center, 10., PANEL);
    pen.circle_stroke(center, 10., Stroke::new(1., ink));
    for dir in [-1., 1.] {
        let edge = center + Vec2::new(dir * 6., 0.);
        for dy in [-3., 3.] {
            pen.line_segment(
                [edge, center + Vec2::new(dir * 3., dy)],
                Stroke::new(1.4, ink),
            );
        }
    }
    caption(ui, rect, peer, frame);
    dragging || touch.hovered()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn divider_tracks_the_fitted_projection_and_clamps_at_the_edges() {
        let rect = Rect::from_min_size(Pos2::new(270., 0.), Vec2::splat(200.));
        for (x, p) in [
            (100., 0),
            (270., 0),
            (319., 25),
            (370., 50),
            (470., 100),
            (600., 100),
        ] {
            assert_eq!(percent(rect, Pos2::new(x, 50.)), p);
        }
    }
}
