use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Default, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Task {
    #[default]
    GenerateMesh,
    InspectMesh,
}
impl Task {
    #[must_use]
    pub const fn model(self, settings: &super::Settings) -> &'static str {
        match self {
            Self::GenerateMesh => settings.variant.model(),
            Self::InspectMesh => "native-glb",
        }
    }
}
