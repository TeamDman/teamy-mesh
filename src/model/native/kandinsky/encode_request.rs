use std::path::Path;

/// Both geometry conditions share one pinned ViT-H+ encoder.
#[derive(Debug)]
pub struct EncodeRequest<'a> {
    pub image: &'a Path,
    pub cuda: bool,
    pub output: Option<&'a Path>,
    pub trace: bool,
    pub compare: Option<&'a Path>,
}
