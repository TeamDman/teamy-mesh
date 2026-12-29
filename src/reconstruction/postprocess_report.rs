use super::SolidReport;
use super::UvReport;
use crate::sdk::Contour;
use crate::sdk::MaterialSampling;
use crate::sdk::Postprocess;
use crate::sdk::Reduction;
use facet::Facet;

/// Input and removal counts cover extraction and cleanup before reduction.
#[derive(Debug, Clone, Copy, Default, Facet, PartialEq, Eq)]
pub struct PostprocessReport {
    pub mode: Postprocess,
    /// None for a preserved input mesh.
    #[facet(default)]
    pub contour: Option<Contour>,
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub solid: Option<SolidReport>,
    #[facet(default)]
    pub reduction: Option<Reduction>,
    #[facet(default)]
    pub midpoint_rounds: Option<usize>,
    /// Rejected edge trials, including repeated trials in separate reduction passes.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub rejected_contacts: Option<u64>,
    /// Rejected moves when projecting a reduced mesh toward the decoded source.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub rejected_projections: Option<u64>,
    /// Present for materials projected from a decoded surface or its sparse volume.
    #[facet(default)]
    pub material_sampling: Option<MaterialSampling>,
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub uv: Option<UvReport>,
    pub input_triangles: usize,
    pub removed_components: usize,
    pub removed_triangles: usize,
    pub smoothing_pairs: usize,
}
