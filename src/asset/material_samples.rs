use facet::Facet;
#[derive(Clone, Debug, Facet, Default, PartialEq)]
pub struct MaterialSamples {
    pub triangles: usize,
    pub roughness: [f64; 2],
    pub metallic: [f64; 2],
}
