use super::EtaBasis;
use super::KandinskyCheckpoint;
use facet::Facet;
use std::fmt::Write;
use std::time::Duration;
/// Average measured rates for this operation. A byte-based ETA applies
/// only to stages such as weight verification with a known byte count.
#[derive(Clone, Debug, Facet, PartialEq, Default)]
pub struct Progress {
    pub phase: String,
    pub elapsed_ms: u64,
    pub bytes_done: u64,
    pub bytes_total: Option<u64>,
    pub items_done: u64,
    pub items_total: Option<u64>,
    pub bytes_per_second: Option<f64>,
    pub items_per_second: Option<f64>,
    pub eta_seconds: Option<f64>,
    /// Preserved across snapshots, including quiet intervals between stage events.
    #[facet(default)]
    pub eta_basis: EtaBasis,
    /// Last durable geometry or texture sampler step. Whole-job progress retains it while
    /// later stages run, without counting work from an earlier attempt.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub kandinsky_checkpoint: Option<KandinskyCheckpoint>,
}
impl Progress {
    pub(crate) fn queued(bytes: u64) -> Self {
        Self {
            phase: "queued".into(),
            items_total: Some(1),
            bytes_total: Some(bytes),
            ..Self::default()
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "Rates are displayed approximations. Integer counters are preserved separately."
    )]
    pub(crate) fn measure(&mut self, elapsed: Duration) {
        self.elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
        let secs = elapsed.as_secs_f64();
        let rate = |n: u64| (n > 0 && secs >= 0.1).then(|| n as f64 / secs);
        self.bytes_per_second = rate(self.bytes_done);
        self.items_per_second = rate(self.items_done);
        self.eta_seconds = match self.eta_basis {
            EtaBasis::Items if self.items_done >= 2 => self
                .items_total
                .zip(self.items_per_second)
                .filter(|(total, _)| *total > self.items_done)
                .map(|(total, r)| (total - self.items_done) as f64 / r),
            EtaBasis::Bytes => self
                .bytes_total
                .zip(self.bytes_per_second)
                // The first weight-load sample can contain only a short
                // header. Limit extrapolation to 100 times the observed work.
                .filter(|(total, _)| {
                    *total > self.bytes_done && self.bytes_done >= total.div_ceil(100)
                })
                .map(|(total, r)| (total - self.bytes_done) as f64 / r),
            EtaBasis::Items | EtaBasis::Unavailable => None,
        };
    }
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "Human display rounds quantities. JobSnapshot preserves the raw counts."
    )]
    pub fn label(&self) -> String {
        let mut s = format!(
            "{} / {} {}",
            self.items_done,
            self.items_total
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
            if self.items_total == Some(1) {
                "item"
            } else {
                "items"
            },
        );
        if self.bytes_done > 0 || self.bytes_total.is_some() {
            s.push_str("   ·   ");
            s.push_str(&Self::size(self.bytes_done as f64));
        }
        if let Some(total) = self.bytes_total {
            s.push_str(" / ");
            s.push_str(&Self::size(total as f64));
        }
        if let Some(rate) = self.bytes_per_second {
            s.push_str("   ·   ");
            s.push_str(&Self::size(rate));
            s.push_str("/s");
        }
        if let Some(rate) = self.items_per_second {
            let _ = write!(s, "   ·   {}", Self::item_speed(rate));
        }
        if let Some(eta) = self.eta_seconds {
            let _ = write!(s, "   ·   {} left", Self::time(eta));
        }
        s
    }
    fn time(seconds: f64) -> String {
        if seconds < 60. {
            return format!("{seconds:.1} s");
        }
        let Ok(span) = Duration::try_from_secs_f64(seconds.round()) else {
            return "unknown".to_owned();
        };
        let total = span.as_secs();
        if total < 3600 {
            format!("{} min {:02} s", total / 60, total % 60)
        } else {
            format!("{} h {:02} min", total / 3600, total / 60 % 60)
        }
    }
    pub(crate) fn item_speed(rate: f64) -> String {
        if rate > 0.0 && rate < 0.1 {
            format!("{}/item", Self::time(rate.recip()))
        } else if rate >= 1_000_000. {
            format!("{:.1}M items/s", rate / 1_000_000.)
        } else if rate >= 1_000. {
            format!("{:.1}k items/s", rate / 1_000.)
        } else {
            format!("{rate:.2} items/s")
        }
    }
    #[must_use]
    pub fn size(mut bytes: f64) -> String {
        for unit in ["B", "KiB", "MiB", "GiB", "TiB", "PiB"] {
            if bytes < 1024. || unit == "PiB" {
                return if unit == "B" {
                    format!("{bytes:.0} B")
                } else {
                    format!("{bytes:.1} {unit}")
                };
            }
            bytes /= 1024.;
        }
        String::new()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slow_rates_and_multihour_estimates_keep_meaningful_units() {
        let mut step = Progress {
            items_done: 2,
            items_total: Some(362),
            ..Progress::default()
        };
        step.measure(Duration::from_secs(80));
        assert!(step.label().contains("40.0 s/item"));
        assert!(step.label().contains("4 h 00 min left"));
        assert_eq!(step.items_per_second, Some(0.025));
        assert_eq!(step.eta_seconds, Some(14400.0));
    }

    #[test]
    fn duration_basis_survives_serialization_and_rerating() -> eyre::Result<()> {
        let mut work = Progress {
            items_done: 3,
            items_total: Some(6),
            bytes_done: 100,
            bytes_total: Some(400),
            eta_basis: EtaBasis::Bytes,
            ..Progress::default()
        };
        work.measure(Duration::from_secs(2));
        assert_eq!(work.eta_seconds, Some(6.));
        let mut work: Progress = facet_json::from_str(&facet_json::to_string(&work)?)?;
        work.measure(Duration::from_secs(4));
        assert_eq!(work.eta_seconds, Some(12.));
        work.eta_basis = EtaBasis::Unavailable;
        work.measure(Duration::from_secs(8));
        assert_eq!(work.eta_seconds, None);
        assert_eq!(work.items_per_second, Some(0.375));
        assert_eq!(work.bytes_per_second, Some(12.5));
        Ok(())
    }
    #[test]
    fn a_weight_header_does_not_predict_the_full_transfer() {
        let mut work = Progress {
            bytes_done: 18_680,
            bytes_total: Some(9_785_993_464),
            eta_basis: EtaBasis::Bytes,
            ..Progress::default()
        };
        work.measure(Duration::from_millis(122));
        assert!(work.bytes_per_second.is_some());
        assert_eq!(work.eta_seconds, None);
        work.bytes_done = 97_859_934;
        work.measure(Duration::from_secs(1));
        assert_eq!(work.eta_seconds, None);
        work.bytes_done += 1;
        work.measure(Duration::from_secs(1));
        assert!(work.eta_seconds.is_some_and(|s| (98.9..=99.0).contains(&s)));
    }

    #[test]
    fn byte_basis_never_guesses_an_unknown_total() {
        let mut work = Progress {
            items_done: 3,
            items_total: Some(4),
            bytes_done: 42,
            eta_basis: EtaBasis::Bytes,
            ..Progress::default()
        };
        work.measure(Duration::from_secs(1));
        assert_eq!(work.eta_seconds, None);
        work.bytes_total = Some(42);
        work.measure(Duration::from_secs(2));
        assert_eq!(work.eta_seconds, None);
        assert_eq!(Progress::item_speed(45_234.0), "45.2k items/s");
        assert_eq!(Progress::item_speed(3_458_720.0), "3.5M items/s");
    }

    #[test]
    fn measurements_are_independent() {
        let mut p = Progress {
            bytes_done: 1_048_576,
            items_total: Some(5),
            ..Progress::default()
        };
        p.measure(Duration::from_secs(2));
        assert_eq!(p.bytes_per_second, Some(524_288.));
        assert_eq!(p.eta_seconds, None);
        assert_eq!(p.items_per_second, None);
        assert!(p.label().contains("512.0 KiB/s"));
        p.items_done = 2;
        p.measure(Duration::from_secs(4));
        assert_eq!(p.eta_seconds, Some(6.));
        p.items_total = None;
        p.measure(Duration::from_secs(5));
        assert_eq!(p.eta_seconds, None);
    }
}
