use crate::model::DecodeReport;
use eyre::Result;
use eyre::eyre;
/// Exact checked data backing the positions and indices used by projection.
/// GLB uses the entire file because accessors can alias other buffer views.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum GeometryKey {
    Glb(String),
    Decoded { vertices: String, triangles: String },
}

impl GeometryKey {
    pub(super) fn decoded(geometry: &DecodeReport) -> Result<Self> {
        let digest = |name: &str| {
            geometry
                .files
                .get(name)
                .cloned()
                .ok_or_else(|| eyre!("Missing digest for {name}"))
        };
        Ok(Self::Decoded {
            vertices: digest("vertices.f32")?,
            triangles: digest("triangles.u32")?,
        })
    }
}
