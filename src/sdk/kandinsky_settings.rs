use super::KandinskyOutput;
use facet::Facet;

/// Independent geometry export budget. TRELLIS.2 controls survive switching profiles.
#[derive(Clone, Copy, Debug, Facet, PartialEq, Eq)]
pub struct KandinskySettings {
    pub triangles: u32,
    #[facet(default)]
    pub output: KandinskyOutput,
}
impl KandinskySettings {
    #[must_use]
    pub const fn textured(self) -> bool {
        matches!(self.output, KandinskyOutput::Textured)
    }
}
impl Default for KandinskySettings {
    fn default() -> Self {
        Self {
            triangles: 600_000,
            output: KandinskyOutput::Geometry,
        }
    }
}
