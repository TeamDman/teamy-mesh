use crate::sdk::GpuStageMemory;
use crate::sdk::JobCheckpoint;
use crate::sdk::JobVolume;
use crate::sdk::Progress;
use std::time::Duration;
use std::time::Instant;

#[derive(Debug, Clone)]
pub(super) struct Counters {
    pub(super) job: Progress,
    pub(super) step: Option<Progress>,
    pub(super) observed_at: Instant,
    pub(super) last_checkpoint: Option<JobCheckpoint>,
    pub(super) gpu_stages: Vec<GpuStageMemory>,
    pub(super) volume: Option<JobVolume>,
}

impl Counters {
    /// Extend the last measured time on a snapshot copy only. A long decoder
    /// call contributes elapsed time but cannot advance either work counter.
    pub(super) fn refresh(&mut self, now: Instant) {
        if let Some(step) = &mut self.step {
            let elapsed = Duration::from_millis(step.elapsed_ms)
                .saturating_add(now.saturating_duration_since(self.observed_at));
            step.measure(elapsed);
            self.observed_at = now;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_intervals_affect_measured_rates_without_inventing_work() {
        let start = Instant::now();
        let mut counters = Counters {
            job: Progress::queued(200),
            step: Some(Progress {
                elapsed_ms: 2000,
                bytes_done: 80,
                items_done: 2,
                items_total: Some(6),
                ..Progress::default()
            }),
            observed_at: start,
            last_checkpoint: None,
            volume: None,
            gpu_stages: Vec::new(),
        };
        counters.refresh(start + Duration::from_secs(3));
        counters.refresh(start + Duration::from_secs(6));
        let step = counters.step.unwrap();
        assert_eq!(step.elapsed_ms, 8000);
        assert_eq!(step.bytes_done, 80);
        assert_eq!(step.items_done, 2);
        assert_eq!(step.bytes_per_second, Some(10.));
        assert_eq!(step.items_per_second, Some(0.25));
        assert_eq!(step.eta_seconds, Some(16.));
        assert_eq!(counters.job, Progress::queued(200));
    }
}
