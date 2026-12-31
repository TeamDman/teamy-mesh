use crate::sdk::JobId;
use crate::studio::Action;
use arbitrary::Arbitrary;
use facet::Facet;

#[derive(Facet, Arbitrary, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum JobAction {
    /// Show the selected revision.
    #[default]
    Open,
    /// Navigate to the worker setup for this job's model.
    Setup,
    /// Resume verified checkpoints in a separate revision.
    Retry,
    /// Start again from the staged inputs, including any selected shape, without checkpoints.
    Fresh,
    /// Add PBR maps to a completed Kandinsky geometry revision.
    AddTextures,
    /// Request cancellation of this job.
    Cancel,
}

impl JobAction {
    pub(super) fn operation(self, id: JobId) -> Action {
        match self {
            Self::Open => Action::Job(id),
            Self::Setup => Action::JobSetup(id),
            Self::Retry => Action::Retry(id),
            Self::Fresh => Action::StartOver(id),
            Self::AddTextures => Action::AddTextures(id),
            Self::Cancel => Action::Cancel(id),
        }
    }
}
