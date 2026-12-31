use super::Component;
use super::MaterialSamples;
use super::OverlapReport;
use facet::Facet;
/// Counts after welding exact positions. UV seams retain their original vertices.
#[derive(Clone, Debug, Facet, Default, PartialEq)]
pub struct Inspection {
    pub generator: Option<String>,
    pub bytes: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub bounds: [[f32; 3]; 2],
    pub double_sided: bool,
    pub components: usize,
    pub negative_volume_components: usize,
    pub largest_components: Vec<Component>,
    pub welded_vertices: usize,
    pub boundary_edges: usize,
    pub nonmanifold_edges: usize,
    pub winding_conflicts: usize,
    pub split_fan_vertices: usize,
    pub euler_characteristic: i64,
    pub opposed_normals: usize,
    pub degenerate_triangles: usize,
    pub zero_uv_triangles: usize,
    pub non_unit_normals: usize,
    pub uv_range: [[f32; 2]; 2],
    pub material_samples: MaterialSamples,
    pub material: String,
    pub embedded_maps: Vec<String>,
    pub texture_size: [u32; 2],
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub overlaps: Option<OverlapReport>,
    pub review: Vec<String>,
}
impl Inspection {
    /// Candidate for corner indexing. Export also verifies the entire file against the native encoder.
    #[must_use]
    pub fn supports_indexing(&self) -> bool {
        self.generator.as_deref() == Some("Teamy Mesh (Rust)")
            && !self.embedded_maps.is_empty()
            && self.triangles > 0
            && self.triangles.checked_mul(3) == Some(self.vertices)
    }

    pub(super) fn flag(&mut self) {
        for (name, count) in [
            ("boundary_edges", self.boundary_edges),
            ("nonmanifold_edges", self.nonmanifold_edges),
            ("winding_conflicts", self.winding_conflicts),
            ("split_fan_vertices", self.split_fan_vertices),
            ("opposed_normals", self.opposed_normals),
            ("degenerate_triangles", self.degenerate_triangles),
            ("zero_uv_triangles", self.zero_uv_triangles),
            ("non_unit_normals", self.non_unit_normals),
            (
                "negative_volume_components",
                self.negative_volume_components,
            ),
        ] {
            if count != 0 {
                self.review.push(name.to_owned());
            }
        }
    }
}
