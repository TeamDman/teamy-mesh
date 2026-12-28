//! egui's real tessellation and texture deltas, painted without native window or GPU.
//! Adapted from the Teamy Git virtual viewport (5aca4fd9).
use super::StudioApp;
use super::raster::SoftwarePainter;
use crate::window::Geometry;
use eframe::egui::Context;
use eframe::egui::Event;
use eframe::egui::Pos2;
use eframe::egui::RawInput;
use eframe::egui::Rect;
use eframe::egui::Vec2;
use eframe::egui::ViewportCommand;
use eframe::egui::ViewportId;
use eframe::egui::emath::TSTransform;
use eframe::egui::epaint::Primitive;
use eyre::Result;
use eyre::eyre;
use std::mem::take;
use std::sync::Arc;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "Checked viewport geometry fits the bounded rasterizer before every frame"
)]
pub(super) fn run(
    ctx: &Context,
    app: &mut StudioApp,
    size: Geometry,
    cancel: &CancellationScope,
) -> Result<()> {
    let mut painter = SoftwarePainter::with_clear_color([0., 0., 0., 1.]);
    let start = Instant::now();
    let mut events = Vec::new();
    let (wake, signal) = mpsc::sync_channel(1);
    let owner = thread::current().id();
    ctx.set_request_repaint_callback(move |_| {
        if thread::current().id() != owner {
            let _ = wake.try_send(());
        }
    });
    let mut geometry = size;
    loop {
        cancel.bail_if_cancelled()?;
        let size = Vec2::new(geometry.width as f32, geometry.height as f32);
        let rect = Rect::from_min_size(Pos2::ZERO, size);
        let mut input = RawInput {
            screen_rect: Some(rect),
            time: Some(start.elapsed().as_secs_f64()),
            max_texture_side: Some(8192),
            events: take(&mut events),
            ..RawInput::default()
        };
        let root = input.viewports.entry(ViewportId::ROOT).or_default();
        root.native_pixels_per_point = Some(geometry.scale);
        root.inner_rect = Some(rect);
        root.outer_rect = Some(rect);
        root.focused = Some(true);
        let mut out = ctx.run_ui(input, |ui| app.draw(ui));
        let free = take(&mut out.textures_delta.free);
        let changes = take(&mut out.textures_delta.set);
        let viewport = out
            .viewport_output
            .remove(&ViewportId::ROOT)
            .ok_or_else(|| eyre!("Missing virtual viewport"))?;
        painter.update(
            changes
                .into_iter()
                .flat_map(|(id, changes)| changes.into_iter().map(move |delta| (id, delta))),
        )?;
        for command in viewport.commands {
            match command {
                ViewportCommand::Close => return Ok(()),
                ViewportCommand::Screenshot(user_data) => {
                    let scale = out.pixels_per_point;
                    let pixels = [size.x, size.y].map(|x| (x * scale).round() as u16);
                    let mut primitives = ctx.tessellate(take(&mut out.shapes), scale);
                    let transform = TSTransform::from_scaling(scale);
                    for primitive in &mut primitives {
                        primitive.clip_rect = transform * primitive.clip_rect;
                        if let Primitive::Mesh(mesh) = &mut primitive.primitive {
                            mesh.transform(transform);
                        }
                    }
                    let image = painter.paint(pixels, &primitives)?;
                    events.push(Event::Screenshot {
                        viewport_id: ViewportId::ROOT,
                        user_data,
                        image: Arc::new(image),
                    });
                }
                _ => {}
            }
        }
        painter.free(&free);
        if let Some(next) = app.next_geometry.take() {
            geometry = next.validate()?;
            continue;
        }
        if events.is_empty() {
            let wait = viewport
                .repaint_delay
                .clamp(Duration::from_millis(12), Duration::from_secs(1));
            let _ = signal.recv_timeout(wait);
        }
    }
}
