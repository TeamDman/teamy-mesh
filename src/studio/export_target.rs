use crate::asset::ExportPart;
use facet::Facet;
use std::path::PathBuf;
#[derive(Debug, Clone, Facet)]
pub struct ExportTarget {
    pub output: PathBuf,
    pub part: ExportPart,
}
