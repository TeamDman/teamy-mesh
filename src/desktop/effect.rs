use super::frame::Frame;
use crate::window::Geometry;
use eframe::egui::ColorImage;
use std::sync::Arc;
use std::sync::mpsc::SyncSender;

#[derive(Debug)]
pub(super) enum Effect {
    Update(Box<Frame>),
    Visibility(bool),
    Resize(Geometry),
    Capture(SyncSender<Arc<ColorImage>>),
    WorkerCommandFinished,
    Close,
    Failed(String),
}
