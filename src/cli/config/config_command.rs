use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Debug, Facet, Arbitrary, PartialEq)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum ConfigCommand {
    /// Show the resolved local model paths and optional machine.
    Show(super::show::ConfigShowArgs),
    /// Check local weight lengths against the pinned workflow without loading a model.
    Validate(super::validate::ConfigValidateArgs),
    /// Set explicit local weight paths or an existing Podman machine.
    Set(super::set::ConfigSetArgs),
    /// Clear explicit configuration and return to discovery. Preserves weights.
    Clear(super::clear::ConfigClearArgs),
}
