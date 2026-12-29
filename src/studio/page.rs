use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Default, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Page {
    #[default]
    Viewport,
    Input,
    Topology,
    Textures,
    Jobs,
    Setup,
    Volume,
    Compare,
    Timing,
    Cutout,
    Overlaps,
    ExportTiming,
}
impl Page {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Viewport => "Viewport",
            Self::Input => "Input",
            Self::Topology => "Topology",
            Self::Textures => "Textures",
            Self::Jobs => "Jobs",
            Self::Setup => "Setup",
            Self::Volume => "Volume",
            Self::Compare => "Compare",
            Self::Timing => "Timing",
            Self::Cutout => "Cutout",
            Self::Overlaps => "Intersections",
            Self::ExportTiming => "Export timing",
        }
    }
}
