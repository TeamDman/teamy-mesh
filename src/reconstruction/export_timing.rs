//! Non-overlapping wall times inside a single successful native export.
use crate::sdk::Progress;
use facet::Facet;
use std::time::Duration;

#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct ExportPhase {
    pub name: String,
    pub elapsed_us: u64,
}

/// Successive observations of the same operation do not start a new phase.
/// A later return to a completed operation creates a new interval.
#[derive(Clone, Debug, Default, Facet, PartialEq, Eq)]
pub struct ExportTiming {
    pub elapsed_us: u64,
    pub phases: Vec<ExportPhase>,
}

impl ExportTiming {
    #[must_use]
    pub fn consistent(&self) -> bool {
        !self.phases.is_empty()
            && self.phases.iter().all(|phase| !phase.name.is_empty())
            && self
                .phases
                .iter()
                .try_fold(0_u64, |sum, p| sum.checked_add(p.elapsed_us))
                == Some(self.elapsed_us)
    }
}

#[derive(Default)]
pub(super) struct ExportClock {
    start: Duration,
    phases: Vec<ExportPhase>,
}

fn micros(value: Duration) -> u64 {
    u64::try_from(value.as_micros()).unwrap_or(u64::MAX)
}

impl ExportClock {
    fn close(&mut self, now: Duration) {
        if let Some(previous) = self.phases.last_mut() {
            // Quantize shared boundaries, not each duration independently.
            previous.elapsed_us = micros(now).saturating_sub(micros(self.start));
            self.start = now;
        }
    }

    pub(super) fn observe(&mut self, phase: &str, pulse: &mut Progress, now: Duration) {
        if self.phases.last().is_none_or(|p| p.name != phase) {
            self.close(now);
            self.phases.push(ExportPhase {
                name: phase.to_owned(),
                elapsed_us: 0,
            });
        }
        if pulse.phase != phase {
            phase.clone_into(&mut pulse.phase);
        }
        pulse.measure(now.saturating_sub(self.start));
    }

    pub(super) fn finish(mut self, elapsed: Duration) -> ExportTiming {
        self.close(elapsed);
        ExportTiming {
            elapsed_us: micros(elapsed),
            phases: self.phases,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_callbacks_share_one_timeline_without_resetting_counts() {
        let mut c = ExportClock::default();
        let mut pulse = Progress {
            items_done: 4,
            ..Progress::default()
        };
        c.observe("Reading", &mut pulse, Duration::from_nanos(750));
        c.observe(
            "Reading",
            &mut Progress::default(),
            Duration::from_nanos(1_500),
        );
        c.observe(
            "Encoding",
            &mut Progress::default(),
            Duration::from_nanos(2_999),
        );
        c.observe("Reading", &mut pulse, Duration::from_nanos(5_050));
        assert_eq!(pulse.items_done, 4);
        let mut timing = c.finish(Duration::from_nanos(8_100));
        assert!(timing.consistent());
        assert_eq!(timing.elapsed_us, 8);
        assert_eq!(
            timing
                .phases
                .iter()
                .map(|p| p.elapsed_us)
                .collect::<Vec<_>>(),
            [2, 3, 3]
        );
        timing.phases[0].elapsed_us = u64::MAX;
        assert!(!timing.consistent());
    }
}
