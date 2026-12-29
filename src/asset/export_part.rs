use arbitrary::Arbitrary;
use facet::Facet;
/// What to export from an audited asset.
#[derive(Facet, Arbitrary, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum ExportPart {
    #[default]
    Model,
    BaseColor,
    MetallicRoughness,
    /// Compact native GLB. Preserve UV seams and normal splits.
    Indexed,
}
