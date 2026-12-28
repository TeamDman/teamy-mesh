use crate::asset::Inspection;
use crate::sdk::Progress;
use facet::Facet;
use std::path::PathBuf;

/// The reduction target is a request. Inspection reports the actual triangle count.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct AssemblyReport {
    pub source_triangles: usize,
    pub extracted_triangles: usize,
    pub requested_triangles: Option<u32>,
    pub charts: usize,
    pub remesh: Option<u32>,
    pub output: PathBuf,
    pub sha256: String,
    pub inspection: Inspection,
    pub progress: Progress,
}
