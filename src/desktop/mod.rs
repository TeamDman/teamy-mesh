//! Desktop and virtual front ends. The owner thread handles effects and the UI thread paints snapshots.
mod command;
mod comparison;
mod controls;
mod cutout;
mod effect;
mod frame;
mod grid_limit;
mod headless;
mod images;
mod job_progress;
#[path = "../../resources/mark.rs"]
mod mark;
mod owner;
mod pages;
mod pair_view;
mod picker;
mod raster;
mod studio_app;
mod theme;
mod timing;
mod viewport;
mod views;
mod worker_change;
use crate::window::Launch;
use eframe::egui::Context;
use eframe::egui::IconData;
use eframe::egui::ViewportBuilder;
use eyre::Result;
use owner::Owner;
use studio_app::StudioApp;
use teamy_cancellation::CancellationScope;

#[expect(
    clippy::cast_precision_loss,
    reason = "Window sizes are validated to fit a u16 physical viewport"
)]
pub(crate) fn run(options: Launch, cancel: &CancellationScope) -> Result<()> {
    let geometry = options.geometry.validate()?;
    let headless = options.headless;
    let owner = Owner::new(options, cancel)?;
    if headless {
        let ctx = Context::default();
        let mut app = StudioApp::new(&ctx, owner, cancel);
        headless::run(&ctx, &mut app, geometry, cancel)?;
    } else {
        let native = eframe::NativeOptions {
            viewport: ViewportBuilder::default()
                .with_title("Teamy Mesh")
                .with_icon(IconData {
                    rgba: include_bytes!(concat!(env!("OUT_DIR"), "/mesh.rgba")).to_vec(),
                    width: 64,
                    height: 64,
                })
                .with_inner_size([geometry.width as f32, geometry.height as f32])
                .with_min_inner_size([480., 360.])
                .with_active(false),
            renderer: eframe::Renderer::Glow,
            ..Default::default()
        };
        let scope = cancel.clone();
        eframe::run_native(
            "Teamy Mesh",
            native,
            Box::new(move |cc| Ok(Box::new(StudioApp::new(&cc.egui_ctx, owner, &scope)))),
        )
        .map_err(|e| eyre::eyre!("Starting native Mesh window: {e}"))?;
    }
    Ok(())
}
