use facet::Facet;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Default)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum JobState {
    #[default]
    Queued,
    Running,
    Cancelling,
    Cancelled,
    Failed,
    Succeeded,
    Partial,
}
impl JobState {
    #[must_use]
    pub const fn terminal(self) -> bool {
        matches!(
            self,
            Self::Cancelled | Self::Failed | Self::Succeeded | Self::Partial
        )
    }
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Queued => "Queued",
            Self::Running => "Running",
            Self::Cancelling => "Cancelling",
            Self::Cancelled => "Cancelled",
            Self::Failed => "Failed",
            Self::Succeeded => "Succeeded",
            Self::Partial => "Partial",
        }
    }
}
