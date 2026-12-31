use std::path::Path;

/// Independent restart point between the two geometry flows.
#[derive(Debug)]
pub struct AnchorRequest<'a> {
    pub surface: &'a Path,
    pub seed: u32,
    pub output: &'a Path,
    pub compare: Option<&'a Path>,
}
