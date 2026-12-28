use facet::Facet;
#[derive(Clone, Debug, Facet, Default, PartialEq)]
pub struct Component {
    pub triangles: usize,
    pub signed_volume: f64,
}
