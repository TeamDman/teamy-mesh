use super::Backend;
use super::Client;
use super::JobId;
use super::JobSpec;
use super::RetryMode;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

/// The chosen terminal revision supplies the input and backend. Only a
/// resume depends on the first job that owns its private checkpoints.
pub(super) struct RetainedJob {
    pub spec: JobSpec,
    pub backend: Option<Backend>,
    pub mode: RetryMode,
}
impl RetainedJob {
    pub fn check_backend(&self, owner: Backend) -> Result<()> {
        if self.spec.recovery_id.is_some() || self.spec.geometry_source.is_some() {
            ensure!(
                self.backend == Some(owner),
                "Retry with the original native backend, or submit a new job"
            );
        }
        Ok(())
    }

    /// Called with the profile gate held. The queue includes the active job.
    pub fn check_queue(
        &self,
        client: &Client,
        queue: &[JobId],
        cancel: &CancellationScope,
    ) -> Result<()> {
        let (RetryMode::Resume, Some(chain)) = (self.mode, self.spec.recovery_id.as_ref()) else {
            return Ok(());
        };
        for id in queue {
            cancel.bail_if_cancelled()?;
            ensure!(
                client.spec(id)?.recovery_id.as_ref() != Some(chain),
                "Job {id} is already using these checkpoints. Wait for it to finish before retrying."
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::GeometrySource;
    use super::super::Settings;
    use super::super::Task;
    use super::super::replace;
    use super::*;
    use std::fs;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn resume_excludes_other_owners_of_the_same_chain_but_a_fresh_retry_is_independent()
    -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let scratch = tempfile::tempdir()?;
            let client = Client::at(scratch.path())?;
            let id = JobId::new();
            let chain = JobId::new();
            let origin = GeometrySource {
                id: JobId::new(),
                sha256: "a".repeat(64),
            };
            let mut retry = RetainedJob {
                spec: JobSpec {
                    task: Task::GenerateMesh,
                    settings: Settings::default(),
                    input_sha256: "a".repeat(64),
                    output: None,
                    created_utc_ms: 1,
                    generation: "fixture".into(),
                    geometry_source: Some(origin),
                    recovery_id: Some(chain.clone()),
                },
                backend: Some(Backend::NativeKandinsky),
                mode: RetryMode::Resume,
            };
            let dir = client.job_dir(&id)?;
            fs::create_dir_all(&dir)?;
            replace(&dir.join("request.json"), &retry.spec)?;
            retry.check_queue(&client, &[], &cancel)?;
            let queue = &[id];
            let Err(busy) = retry.check_queue(&client, queue, &cancel) else {
                return Err(eyre::eyre!("Duplicate resume was admitted"));
            };
            assert!(busy.to_string().contains("already using"));
            retry.spec.recovery_id = Some(JobId::new());
            retry.check_queue(&client, queue, &cancel)?;
            retry.spec.recovery_id = Some(chain);
            retry.mode = RetryMode::Fresh;
            retry.check_queue(&client, queue, &cancel)?;
            retry.check_backend(Backend::NativeKandinsky)?;
            let Err(issue) = retry.check_backend(Backend::NativeCpu) else {
                return Err(eyre::eyre!("Backend mismatch accepted"));
            };
            assert!(issue.to_string().contains("original native backend"));
            Ok(())
        })
    }
}
