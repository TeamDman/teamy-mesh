use arbitrary::Arbitrary;
use facet::Facet;

/// Which Rust exporter settings are exposed in the selected studio tab.
/// This affects presentation only. The chosen settings survive both modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet, Arbitrary)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum ControlMode {
    #[default]
    Basic,
    Advanced,
}
