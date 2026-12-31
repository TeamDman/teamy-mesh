use super::Trajectory;
use facet::Facet;

/// A verified restart point within a native diffusion stage. This is separate
/// from measured work done by the current attempt, which may start later.
#[derive(Clone, Copy, Debug, Facet, PartialEq, Eq)]
pub struct KandinskyCheckpoint {
    pub stage: Trajectory,
    pub completed: u16,
    pub total: u16,
    pub restored: bool,
}
impl KandinskyCheckpoint {
    #[must_use]
    pub fn label(self) -> String {
        let action = if self.restored { "Restored" } else { "Saved" };
        format!(
            "{action} checkpoint   ·   {}   ·   step {} of {}",
            self.stage.name(),
            self.completed,
            self.total
        )
    }
}
