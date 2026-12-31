use crate::model::kandinsky::Flow;
use std::path::Path;

/// Select the geometry transformer and its verified inputs explicitly.
#[derive(Debug)]
pub struct FlowRequest<'a> {
    pub stage: Flow,
    pub encoding: &'a Path,
    pub anchors: Option<&'a Path>,
    pub seed: u32,
    pub output: &'a Path,
    pub resume: Option<&'a Path>,
    pub until: Option<u16>,
    pub trace: bool,
    pub compare: Option<&'a Path>,
}
