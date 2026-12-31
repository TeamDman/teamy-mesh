use super::JobId;

/// Native checkpoint policy for a new revision of a retained job.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RetryMode {
    /// Validate and reuse completed stages and durable flow checkpoints.
    #[default]
    Resume,
    /// Retain the validated source, any explicitly selected shape, settings and destination.
    /// Start a separate recovery chain without editing previous attempts.
    Fresh,
}

impl RetryMode {
    pub(super) fn chain(self, original: Option<JobId>, current: &JobId) -> JobId {
        match (self, original) {
            (Self::Resume, Some(previous)) => previous,
            _ => current.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fresh_revisions_never_read_previous_attempts() {
        let original = JobId::new();
        let next = JobId::new();
        assert_eq!(
            RetryMode::default().chain(Some(original.clone()), &next),
            original
        );
        assert_eq!(RetryMode::Fresh.chain(Some(original), &next), next);
        assert_eq!(RetryMode::Resume.chain(None, &next), next);
    }
}
