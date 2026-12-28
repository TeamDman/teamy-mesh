use super::counters::Counters;
#[cfg(feature = "native-encoder")]
use crate::sdk::JobCheckpoint;
#[cfg(feature = "native-encoder")]
use crate::sdk::JobVolume;
use crate::sdk::Progress;
use eyre::Result;
use eyre::eyre;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;
#[cfg(feature = "native-encoder")]
use teamy_cancellation::CancellationScope;

#[derive(Debug, Clone)]
pub(crate) struct Reporter {
    progress: Arc<Mutex<Counters>>,
    started: Instant,
    pub(super) directory: PathBuf,
}
impl Reporter {
    pub(crate) fn new(progress: Progress, directory: &Path) -> Self {
        Self {
            directory: directory.to_owned(),
            progress: Arc::new(Mutex::new(Counters {
                job: progress,
                step: None,
                observed_at: Instant::now(),
                last_checkpoint: None,
                volume: None,
            })),
            started: Instant::now(),
        }
    }
    pub(crate) fn stage(&self, phase: &str) -> Result<()> {
        let mut p = self
            .progress
            .lock()
            .map_err(|e| eyre!("Progress lock poisoned: {e}"))?;
        phase.clone_into(&mut p.job.phase);
        p.step = None;
        tracing::info!(operation="mesh",phase,elapsed_ms=?self.started.elapsed().as_millis(),"Job stage");
        Ok(())
    }
    pub(crate) fn received(&self, bytes: u64) -> Result<()> {
        let mut p = self
            .progress
            .lock()
            .map_err(|e| eyre!("Progress lock poisoned: {e}"))?;
        p.job.bytes_done = bytes;
        Ok(())
    }
    #[cfg(feature = "native-encoder")]
    pub(crate) fn native(&self, step: &Progress, cancel: &CancellationScope) {
        if let Ok(mut counters) = self.progress.lock() {
            counters.job.phase.clone_from(&step.phase);
            counters.step = Some(step.clone());
            counters.observed_at = Instant::now();
        } else {
            cancel.request_cancel("Unable to update native progress");
        }
    }

    #[cfg(feature = "native-encoder")]
    pub(crate) fn checkpoint(&self, receipt: JobCheckpoint) -> Result<()> {
        let mut counters = self
            .progress
            .lock()
            .map_err(|e| eyre!("Progress lock poisoned: {e}"))?;
        counters.last_checkpoint = Some(receipt);
        Ok(())
    }

    #[cfg(feature = "native-encoder")]
    pub(crate) fn occupancy(&self, path: &Path, cancel: &CancellationScope) -> Result<()> {
        // Only expose a receipt after the immutable file has been published.
        // A failed optional preview must not discard completed inference.
        let receipt = match JobVolume::save(path, &self.directory, cancel) {
            Ok(volume) => volume,
            Err(error) => {
                cancel.bail_if_cancelled()?;
                tracing::warn!(%error,"Could not preserve intermediate grid");
                return Ok(());
            }
        };
        self.progress
            .lock()
            .map_err(|e| eyre!("Progress lock poisoned: {e}"))?
            .volume = Some(receipt);
        Ok(())
    }

    pub(super) fn snapshot(&self, completed: bool) -> Result<Counters> {
        let mut p = self
            .progress
            .lock()
            .map_err(|e| eyre!("Progress lock poisoned: {e}"))?
            .clone();
        if completed {
            p.job.items_done = 1;
        }
        let now = Instant::now();
        p.refresh(now);
        p.job.measure(now.saturating_duration_since(self.started));
        Ok(p)
    }
}

#[cfg(all(feature = "native-encoder", test))]
mod tests {
    use super::*;
    use crate::model::Stage;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn grid_receipts_publish_only_after_complete_files_and_survive_later_stages() -> Result<()> {
        use std::fs;
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let root = tempfile::tempdir()?;
            let reporter = Reporter::new(Progress::queued(1), root.path());
            let path = root.path().join("source.u8");
            let mut mask = vec![0; 32768];
            mask[0] = 1;
            fs::write(&path, &mask)?;
            reporter.occupancy(&path, &scope)?;
            let before = reporter.snapshot(false)?.volume.expect("Grid receipt");
            assert_eq!(before.side, 32);
            assert_eq!(before.occupied, 1);
            let saved = root.path().join("occupancy-32.u8");
            assert_eq!(fs::read(&saved)?, mask);
            reporter.stage("next stage")?;
            mask[1] = 1;
            fs::write(&path, &mask)?;
            reporter.occupancy(&path, &scope)?;
            assert_eq!(fs::read(&saved)?[1], 0);
            assert_eq!(reporter.snapshot(false)?.volume, Some(before));
            scope.request_cancel("Fixture cancelled");
            let _ = reporter
                .occupancy(&path, &scope)
                .expect_err("Cancellation must propagate");
            Ok(())
        })
    }

    #[test]
    fn checkpoint_is_retained_while_the_next_stage_runs() -> Result<()> {
        let reporter = Reporter::new(Progress::queued(1), Path::new("."));
        assert!(reporter.snapshot(false)?.last_checkpoint.is_none());
        let restored = JobCheckpoint {
            stage: Stage::Structure,
            completed: 1,
            total: 12,
            restored: true,
        };
        reporter.checkpoint(restored)?;
        reporter.stage("another block")?;
        assert_eq!(reporter.snapshot(false)?.last_checkpoint, Some(restored));
        let saved = JobCheckpoint {
            completed: 2,
            restored: false,
            ..restored
        };
        reporter.checkpoint(saved)?;
        reporter.stage("cancelled")?;
        assert_eq!(reporter.snapshot(false)?.last_checkpoint, Some(saved));
        Ok(())
    }

    #[test]
    fn stage_progress_is_not_whole_job_completion() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let reporter = Reporter::new(Progress::queued(17), Path::new("."));
            reporter.received(17)?;
            reporter.native(
                &Progress {
                    phase: "Structure · step 1".into(),
                    items_done: 60,
                    items_total: Some(630),
                    ..Progress::default()
                },
                &scope,
            );
            let values = reporter.snapshot(false)?;
            assert_eq!(values.job.bytes_done, 17);
            assert_eq!(values.job.items_done, 0);
            assert_eq!(values.job.items_total, Some(1));
            assert_eq!(values.step.expect("flow progress").items_done, 60);
            reporter.stage("publishing")?;
            assert_eq!(reporter.snapshot(true)?.step, None);
            Ok(())
        })
    }
}
