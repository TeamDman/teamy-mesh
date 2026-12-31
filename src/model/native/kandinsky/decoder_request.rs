use crate::model::kandinsky::Flow;
use std::path::Path;

/// Select the geometry decoder and its verified inputs explicitly.
#[derive(Debug)]
pub struct DecoderRequest<'a> {
    pub stage: Flow,
    pub latents: &'a Path,
    pub anchors: Option<&'a Path>,
    pub output: &'a Path,
    /// None stops after occupancy. Some(0) includes sparse attention.
    pub levels: Option<u8>,
    pub surface: bool,
    pub field: bool,
    pub trace: bool,
    pub compare: Option<&'a Path>,
}
