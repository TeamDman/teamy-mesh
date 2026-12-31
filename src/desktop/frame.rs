use crate::window::Window;
use eframe::egui::ColorImage;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub(super) struct Frame {
    pub window: Window,
    pub worker_busy: bool,
    pub input: Option<Arc<ColorImage>>,
    pub conditioning: Option<Arc<ColorImage>>,
    pub model: Option<Arc<ColorImage>>,
    pub peer: Option<Arc<ColorImage>>,
    pub maps: [Option<Arc<ColorImage>>; 2],
}
