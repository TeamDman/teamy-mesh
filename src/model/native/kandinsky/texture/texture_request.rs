use crate::model::kandinsky::TexturePhase;
use std::path::Path;

#[derive(Debug)]
pub struct TextureRequest<'a> {
    pub phase: TexturePhase,
    pub input: &'a Path,
    pub output: &'a Path,
    pub compare: Option<&'a Path>,
    pub trace: bool,
    pub seed: u32,
    pub until: Option<u16>,
    pub resume: Option<&'a Path>,
}
