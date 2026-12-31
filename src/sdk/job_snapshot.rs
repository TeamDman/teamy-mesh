use super::Backend;
use super::GeometrySource;
use super::GpuStageMemory;
use super::JobCheckpoint;
use super::JobError;
use super::JobId;
use super::JobResult;
use super::JobSpec;
use super::JobState;
use super::JobVolume;
use super::Progress;
use super::Settings;
use super::Task;
use facet::Facet;
use std::time::Duration;

/// Durable job record with Teamy AI provider v1 counters at the top level.
#[derive(Clone, Debug, Facet, PartialEq)]
pub struct JobSnapshot {
    pub version: u32,
    pub provider: String,
    pub id: JobId,
    pub capability: Task,
    pub model: String,
    pub settings: Settings,
    /// Present when the job only textures a previously published shape.
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub geometry_source: Option<GeometrySource>,
    pub created_utc_ms: i64,
    pub state: JobState,
    pub stage: String,
    pub elapsed_ms: u64,
    pub bytes_processed: Option<u64>,
    pub bytes_total: Option<u64>,
    pub items_processed: Option<u64>,
    pub items_total: Option<u64>,
    pub bytes_per_second: Option<f64>,
    pub items_per_second: Option<f64>,
    pub eta_ms: Option<u64>,
    pub progress: Progress,
    /// The active backend and nested stage counters remain separate from whole-job totals.
    #[facet(default)]
    pub backend: Option<Backend>,
    #[facet(default)]
    pub stage_progress: Option<Progress>,
    /// Native device passes with measured allocator peaks, retained on failure or cancellation.
    /// The reference worker supplies its full list when the result arrives.
    #[facet(default)]
    pub gpu_stages: Vec<GpuStageMemory>,
    /// Acknowledged native checkpoint, retained across later stages and cancellation.
    #[facet(default)]
    pub last_checkpoint: Option<JobCheckpoint>,
    /// Latest validated native grid. Never treated as an exported result.
    #[facet(default)]
    pub volume: Option<JobVolume>,
    pub result: Option<JobResult>,
    pub error: Option<JobError>,
}
impl JobSnapshot {
    pub(crate) fn new(id: JobId, spec: &JobSpec, size: u64) -> Self {
        Self {
            version: 1,
            provider: "teamy-mesh".to_owned(),
            id,
            capability: spec.task,
            model: spec.task.model(&spec.settings).into(),
            settings: spec.settings,
            geometry_source: spec.geometry_source.clone(),
            created_utc_ms: spec.created_utc_ms,
            state: JobState::Queued,
            stage: "queued".into(),
            elapsed_ms: 0,
            bytes_processed: Some(0),
            bytes_total: Some(size),
            items_processed: Some(0),
            items_total: Some(1),
            bytes_per_second: None,
            items_per_second: None,
            eta_ms: None,
            progress: Progress::queued(size),
            backend: None,
            stage_progress: None,
            gpu_stages: Vec::new(),
            last_checkpoint: None,
            volume: None,
            result: None,
            error: None,
        }
    }
    /// Completed allocator measurements. Older records kept these only in the result.
    /// A peak belongs to one stage. The reference may nest stages, so do not sum them.
    #[must_use]
    pub fn measured_gpu_stages(&self) -> &[GpuStageMemory] {
        self.result
            .as_ref()
            .map_or(&self.gpu_stages, |value| &value.gpu_stages)
    }
    pub(crate) fn update(&mut self, p: Progress) {
        self.stage.clone_from(&p.phase);
        self.elapsed_ms = p.elapsed_ms;
        self.bytes_processed = Some(p.bytes_done);
        self.bytes_total = p.bytes_total;
        self.items_processed = Some(p.items_done);
        self.items_total = p.items_total;
        self.bytes_per_second = p.bytes_per_second;
        self.items_per_second = p.items_per_second;
        self.eta_ms = p
            .eta_seconds
            .and_then(|v| Duration::try_from_secs_f64(v).ok())
            .and_then(|d| u64::try_from(d.as_millis()).ok());
        self.progress = p;
    }
    /// Retain measured rates and completed work on interruption. A terminal
    /// state cannot have time remaining, even on the last nested stage.
    pub(crate) fn clear_finished_estimates(&mut self) {
        if self.state.terminal() {
            self.eta_ms = None;
            self.progress.eta_seconds = None;
            if let Some(step) = &mut self.stage_progress {
                step.eta_seconds = None;
            }
        }
    }
    pub(crate) fn transition(&mut self, state: JobState, phase: &str, error: Option<JobError>) {
        self.state = state;
        phase.clone_into(&mut self.stage);
        phase.clone_into(&mut self.progress.phase);
        self.error = error;
        self.clear_finished_estimates();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finished_jobs_keep_counts_and_rates_without_a_future_eta() {
        let spec = JobSpec {
            task: Task::GenerateMesh,
            settings: Settings::default(),
            input_sha256: String::new(),
            output: None,
            created_utc_ms: 0,
            generation: String::new(),
            recovery_id: None,
            geometry_source: None,
        };
        let mut job = JobSnapshot::new(JobId::new(), &spec, 512);
        let mut progress = Progress {
            items_done: 2,
            items_total: Some(10),
            ..Progress::default()
        };
        progress.measure(Duration::from_secs(2));
        for state in [
            JobState::Cancelled,
            JobState::Failed,
            JobState::Partial,
            JobState::Succeeded,
        ] {
            job.transition(JobState::Running, "testing", None);
            job.update(progress.clone());
            job.stage_progress = Some(progress.clone());
            job.clear_finished_estimates();
            assert_eq!(job.eta_ms, Some(8000));
            job.transition(state, "finished", None);
            assert!(job.eta_ms.is_none() && job.progress.eta_seconds.is_none());
            let step = job.stage_progress.as_ref().expect("Keep the last stage");
            assert!(step.eta_seconds.is_none() && !step.label().contains("left"));
            assert_eq!(step.items_done, 2);
            assert_eq!(step.items_per_second, Some(1.0));
        }
    }
}
