use crate::model::Stage;
use facet::Facet;

/// The last durable CPU step observed by this job. A retry validates its
/// actual packet and regenerated inputs independently of this receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Facet)]
pub struct JobCheckpoint {
    pub stage: Stage,
    pub completed: usize,
    pub total: usize,
    /// True when read back and verified during this job, false after a new commit.
    pub restored: bool,
}

impl JobCheckpoint {
    #[must_use]
    pub fn label(self) -> String {
        let stage = match self.stage {
            Stage::Structure => "Structure",
            Stage::Shape512 => "Coarse shape",
            Stage::Shape1024 => "Fine shape",
            Stage::Texture => "Texture",
        };
        let action = if self.restored { "Restored" } else { "Saved" };
        format!(
            "{action} checkpoint   ·   {stage}   ·   step {} of {}",
            self.completed, self.total
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eyre::Result;

    #[test]
    fn checkpoint_is_a_typed_observation() -> Result<()> {
        let mut saved = JobCheckpoint {
            stage: Stage::Shape1024,
            completed: 2,
            total: 4,
            restored: false,
        };
        let json = facet_json::to_string(&saved)?;
        assert!(json.contains("\"stage\":\"shape1024\""));
        assert_eq!(facet_json::from_str::<JobCheckpoint>(&json)?, saved);
        assert!(saved.label().starts_with("Saved"));
        saved.restored = true;
        assert!(saved.label().starts_with("Restored"));
        assert!(saved.label().ends_with("step 2 of 4"));
        Ok(())
    }
}
