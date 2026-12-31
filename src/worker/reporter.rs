use super::counters::Counters;
#[cfg(feature = "native-encoder")]
use crate::sdk::GpuStageMemory;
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
                gpu_stages: Vec::new(),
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
    pub(crate) fn native(&self, step: &Progress, cancel: &CancellationScope) {
        if let Ok(mut counters) = self.progress.lock() {
            // The CUDA mailbox is polled. Seeing one immutable event again
            // must not reset elapsed time or make a stalled stage look fast.
            if counters.step.as_ref() == Some(step) {
                return;
            }
            counters.job.phase.clone_from(&step.phase);
            if let Some(receipt) = step.kandinsky_checkpoint {
                counters.job.kandinsky_checkpoint = Some(receipt);
            }
            counters.step = Some(step.clone());
            counters.observed_at = Instant::now();
        } else {
            cancel.request_cancel("Unable to update native progress");
        }
    }

    #[cfg(feature = "native-encoder")]
    pub(crate) fn gpu_stage(&self, receipt: GpuStageMemory) -> Result<()> {
        use eyre::ensure;
        let mut p = self
            .progress
            .lock()
            .map_err(|e| eyre!("Progress lock poisoned: {e}"))?;
        ensure!(
            receipt.valid()
                && receipt.peak_reserved_bytes > 0
                && !p
                    .gpu_stages
                    .iter()
                    .any(|r| r.stage == receipt.stage || r.session_pid != receipt.session_pid),
            "Invalid, duplicated or inconsistent native GPU receipt"
        );
        p.gpu_stages.push(receipt);
        Ok(())
    }

    #[cfg(feature = "native-encoder")]
    pub(crate) fn gpu_stages(&self) -> Result<Vec<GpuStageMemory>> {
        Ok(self.snapshot(false)?.gpu_stages)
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
    fn gpu_history_survives_an_interrupted_later_stage_and_starts_fresh_per_job() -> Result<()> {
        let reporter = Reporter::new(Progress::queued(1), Path::new("."));
        let memory = GpuStageMemory {
            board: None,
            allocator_ceiling_mib: Some(4096),
            stage: "Structure".to_owned(),
            reserved_before_bytes: 0,
            peak_reserved_bytes: 4096,
            incremental_reserved_bytes: 4096,
            allocated_before_bytes: 0,
            peak_allocated_bytes: 3333,
            attention_cache_bytes: None,
            residual_page_bytes: None,
            attention_layout: None,
            session_pid: None,
            flow_transfer: None,
            texture_transfer: None,
        };
        reporter.gpu_stage(memory.clone())?;
        assert!(reporter.gpu_stage(memory.clone()).is_err());
        let changed = GpuStageMemory {
            stage: "Shape512".into(),
            session_pid: Some(123),
            ..memory.clone()
        };
        assert!(reporter.gpu_stage(changed).is_err());
        reporter.stage("cancelled")?;
        assert_eq!(reporter.gpu_stages()?, [memory]);
        let next = Reporter::new(Progress::queued(1), Path::new("."));
        assert_eq!(next.gpu_stages()?, [] as [GpuStageMemory; 0]);
        Ok(())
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
    fn verified_geometry_steps_survive_later_stages_without_crediting_prior_work() -> Result<()> {
        use crate::model::kandinsky::Flow;
        use crate::sdk::KandinskyCheckpoint;
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let reporter = Reporter::new(Progress::queued(9), Path::new("."));
            let receipt = KandinskyCheckpoint {
                stage: Flow::Detail.into(),
                completed: 15,
                total: 30,
                restored: true,
            };
            let progress = Progress {
                kandinsky_checkpoint: Some(receipt),
                ..Progress::default()
            };
            reporter.native(&progress, &scope);
            reporter.stage("Reduction")?;
            let job = reporter.snapshot(false)?.job;
            assert_eq!(job.items_done, 0);
            assert_eq!(job.kandinsky_checkpoint, Some(receipt));
            assert!(job.eta_seconds.is_none());
            Ok(())
        })
    }

    #[test]
    fn repeated_child_events_preserve_elapsed_time_without_inventing_work() -> Result<()> {
        use std::time::Duration;
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let reporter = Reporter::new(Progress::queued(17), Path::new("."));
            let mut step = Progress {
                phase: "Structure · verifying".to_owned(),
                elapsed_ms: 1000,
                items_done: 2,
                items_total: Some(8),
                bytes_done: 4,
                ..Progress::default()
            };
            reporter.native(&step, &scope);
            let age = Duration::from_secs(5);
            let then = Instant::now()
                .checked_sub(age)
                .expect("representable test instant");
            reporter.progress.lock().expect("test progress").observed_at = then;
            reporter.native(&step, &scope);
            let stalled = reporter.snapshot(false)?.step.expect("stalled stage");
            assert!(stalled.elapsed_ms >= 6000);
            assert_eq!(stalled.items_done, 2);
            assert_eq!(stalled.bytes_done, 4);
            assert!(stalled.eta_seconds.is_some_and(|s| s >= 18.0));
            step.elapsed_ms = 7000;
            step.items_done = 3;
            reporter.native(&step, &scope);
            let current = reporter.snapshot(false)?.step.expect("advancing stage");
            assert_eq!(current.items_done, 3);
            assert!(current.elapsed_ms >= 7000);
            assert!(reporter.progress.lock().expect("test progress").observed_at > then);
            Ok(())
        })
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
