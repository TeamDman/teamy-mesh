use facet::Facet;

/// The work unit that predicts remaining stage time. Reading a source file
/// cannot predict how long its inference or export will take.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum EtaBasis {
    #[default]
    Items,
    Bytes,
    /// No comparable work units at this level, even when counts are known.
    Unavailable,
}
