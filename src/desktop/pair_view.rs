//! Local projections of the actual GLB corners. The crossing predicate
//! belongs to the asset audit, never to a camera-dependent projection.
use super::command::Command;
use super::theme::BG;
use super::theme::ERR;
use super::theme::LINE;
use super::theme::MINT;
use super::theme::MUTED;
use super::theme::WARN;
use super::theme::muted;
use crate::asset::FacePair;
use crate::asset::OverlapReport;
use crate::preview::Camera;
use crate::studio::Action;
use eframe::egui::Align2;
use eframe::egui::Color32;
use eframe::egui::FontId;
use eframe::egui::Painter;
use eframe::egui::PointerButton;
use eframe::egui::Pos2;
use eframe::egui::Rect;
use eframe::egui::Sense;
use eframe::egui::Shape;
use eframe::egui::Stroke;
use eframe::egui::TextureId;
use eframe::egui::Ui;
use eframe::egui::Vec2;

type Points = [[[f64; 2]; 3]; 2];

fn orbit(camera: Camera) -> impl Fn([f64; 3]) -> [f64; 2] + Copy {
    let (sy, cy) = f64::from(camera.yaw).to_radians().sin_cos();
    let (sp, cp) = f64::from(camera.pitch).to_radians().sin_cos();
    move |[x, y, z]| [x * cy - z * sy, (x * sy + z * cy) * sp - y * cp]
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Narrow only after centering and fitting inside the logical viewport"
)]
fn fit(rect: Rect, points: Points) -> impl Fn([f64; 2]) -> Pos2 + Copy {
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in points.into_iter().flatten() {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]);
    let scale = if span > 0. {
        f64::from(rect.width().min(rect.height())) / span
    } else {
        0.
    };
    move |p| {
        let delta = |k: usize| ((p[k] - f64::midpoint(lo[k], hi[k])) * scale) as f32;
        rect.center() + Vec2::new(delta(0), delta(1))
    }
}

fn paint_triangles(pen: &Painter, projected: [[Pos2; 3]; 2], markers: bool) {
    for (p, color) in projected.into_iter().zip([MINT, WARN]) {
        if markers {
            let center = p[0] + ((p[1] - p[0]) + (p[2] - p[0])) / 3.;
            pen.circle_stroke(center, 8., Stroke::new(3.5, BG));
            pen.circle_stroke(center, 8., Stroke::new(1.6, color));
        }
        // Egui needs clockwise vertices in screen coordinates.
        let mut path = p;
        if (p[1] - p[0]).rot90().dot(p[2] - p[0]) > 0. {
            path.swap(1, 2);
        }
        pen.add(Shape::convex_polygon(
            path.to_vec(),
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 45),
            Stroke::NONE,
        ));
        for i in 0..3 {
            pen.line_segment([p[i], p[(i + 1) % 3]], Stroke::new(1.7, color));
            pen.circle_filled(p[i], 2.6, color);
        }
    }
}

fn crossing_closeup(pen: &Painter, rect: Rect, projected: [[Pos2; 3]; 2], line: [Pos2; 2]) -> f32 {
    // Use the same scale on both axes. A segment seen end-on may
    // project to a point, so always bound close-up magnification.
    let len = line[0].distance(line[1]);
    let zoom = (rect.width().min(rect.height()) * 0.30 / len.max(0.01)).clamp(1., 64.);
    let center = line[0] + (line[1] - line[0]) * 0.5;
    let transform = |p: Pos2| {
        if zoom > 1. {
            rect.center() + (p - center) * zoom
        } else {
            p
        }
    };
    paint_triangles(pen, projected.map(|face| face.map(transform)), false);
    let focus = line.map(transform);
    pen.line_segment(focus, Stroke::new(5.4, BG));
    pen.line_segment(focus, Stroke::new(3., ERR));
    for tip in focus {
        pen.circle_filled(tip, 4.2, BG);
        pen.circle_filled(tip, 3., ERR);
    }
    if zoom > 1. && rect.height() >= 160. && rect.width() >= 238. {
        let side = (rect.width().min(rect.height()) * 0.28).min(102.);
        let end = rect.max - Vec2::splat(3.);
        let inset = Rect::from_min_max(end - Vec2::splat(side), end);
        pen.rect_filled(inset.expand(2.), 6., LINE);
        pen.rect_filled(inset, 5., BG);
        let ratio = (side - 14.) / rect.size().max_elem();
        let overview = |p: Pos2| inset.center() + (p - rect.center()) * ratio;
        for (points, color) in projected.into_iter().zip([MINT, WARN]) {
            pen.add(Shape::closed_line(
                points.map(overview).to_vec(),
                Stroke::new(1.2, color),
            ));
        }
        pen.circle_stroke(overview(center), 4., Stroke::new(1.8, ERR));
    }
    zoom
}

fn atlas(pen: &Painter, rect: Rect, texture: TextureId, points: Points) {
    let side = rect.width().min(rect.height());
    let square = Rect::from_center_size(rect.center(), Vec2::splat(side));
    pen.image(
        texture,
        square,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1., 1.)),
        Color32::from_gray(130),
    );
    let corners = [[[0., 0.], [0., 1.], [1., 1.]]; 2];
    let pixel = fit(square, corners);
    paint_triangles(pen, points.map(|tri| tri.map(pixel)), true);
}

fn diagram(
    ui: &mut Ui,
    height: f32,
    title: &str,
    points: Points,
    crossing: Option<[[f64; 2]; 2]>,
    interactive: bool,
    texture: Option<TextureId>,
) -> Vec2 {
    let sense = if interactive {
        Sense::drag()
    } else {
        Sense::hover()
    };
    let (area, response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), sense);
    let rect = Rect::from_min_max(area.min + Vec2::new(12., 32.), area.max - Vec2::splat(12.));
    let pen = ui.painter_at(area);
    pen.rect_filled(area, 7., BG);
    for i in 1_i16..6 {
        let t = f32::from(i) / 6.;
        let x = rect.left() + t * rect.width();
        let y = rect.top() + t * rect.height();
        pen.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
            Stroke::new(0.5, LINE),
        );
        pen.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(0.5, LINE),
        );
    }
    // UV markers can lie exactly on the image border. Include the full
    // eight-point ring, its dark outline and a point of antialiasing.
    let margin = if texture.is_some() { 11. } else { 5. };
    let plot = pen.with_clip_rect(rect.expand(margin).intersect(pen.clip_rect()));
    let pixel = fit(rect, points);
    let projected = points.map(|tri| tri.map(pixel));
    let zoom = if let Some(segment) = crossing {
        crossing_closeup(&plot, rect, projected, segment.map(pixel))
    } else if let Some(map) = texture
        && points
            .iter()
            .flatten()
            .flatten()
            .all(|uv| (0.0..=1.0).contains(uv))
    {
        atlas(&plot, rect, map, points);
        1.
    } else {
        paint_triangles(&plot, projected, false);
        1.
    };
    let title = if zoom > 1. {
        format!("{title}  ·  {zoom:.1}×")
    } else {
        title.to_owned()
    };
    pen.text(
        area.min + Vec2::new(10., 8.),
        Align2::LEFT_TOP,
        title,
        FontId::proportional(13.),
        MUTED,
    );
    if interactive && response.dragged_by(PointerButton::Primary) {
        response.drag_delta()
    } else {
        Vec2::ZERO
    }
}

fn browse(ui: &mut Ui, pair: &FacePair, report: &OverlapReport, out: &mut Vec<Command>) {
    if ui.small_button("All pairs").clicked() {
        out.push(Command::Edit(Action::ClearPair));
    }
    ui.colored_label(MINT, format!("Face {}", pair.faces[0]));
    ui.colored_label(WARN, format!("Face {}", pair.faces[1]));
    let mut examples = report.geometry.examples.clone();
    for ids in &report.uv.examples {
        if !examples.contains(ids) {
            examples.push(*ids);
        }
    }
    if let Some(i) = examples.iter().position(|ids| *ids == pair.faces)
        && examples.len() > 1
    {
        if ui.small_button("Prev").clicked() {
            out.push(Command::Edit(Action::Pair(
                examples[(i + examples.len() - 1) % examples.len()],
            )));
        }
        if ui.small_button("Next").clicked() {
            out.push(Command::Edit(Action::Pair(
                examples[(i + 1) % examples.len()],
            )));
        }
    }
}

pub(super) fn detail(
    ui: &mut Ui,
    height: f32,
    pair: &FacePair,
    report: &OverlapReport,
    mut camera: Camera,
    map: Option<TextureId>,
    out: &mut Vec<Command>,
) {
    ui.horizontal_wrapped(|ui| browse(ui, pair, report, out));
    let projection = orbit(camera);
    let points = pair.positions.map(|face| face.map(projection));
    let segment = pair.crossing.map(|s| s.map(projection));
    let surface = if segment.is_some() {
        "3D  ·  Crossing"
    } else if pair.coplanar_overlap {
        "3D  ·  Coplanar overlap"
    } else {
        "3D  ·  No overlap"
    };
    let texture = if pair.uv_overlap {
        "UV  ·  Overlap"
    } else {
        "UV  ·  No overlap"
    };
    let size = (height - 74.).clamp(105., 460.);
    ui.columns(2, |cols| {
        let delta = diagram(&mut cols[0], size, surface, points, segment, true, None);
        if delta != Vec2::ZERO {
            camera.orbit(delta.x, delta.y);
            out.push(Command::Edit(Action::Camera(camera)));
        }
        diagram(
            &mut cols[1],
            size,
            texture,
            pair.uv,
            None,
            false,
            if pair.uv_overlap { None } else { map },
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(muted("Drag the 3D view to orbit."));
        if segment.is_some() {
            ui.colored_label(ERR, "Pink marks the crossing.");
        }
    });
}
