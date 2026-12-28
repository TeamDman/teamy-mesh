use facet::Facet;
use std::fmt::Write;
use std::time::Duration;
/// Rates are whole-job averages. An input byte rate never predicts model completion.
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
        self.eta_seconds = match (self.items_total, self.items_per_second) {
            (Some(total), Some(r)) if self.items_done >= 2 && total > self.items_done => {
                Some((total - self.items_done) as f64 / r)
            }
            _ => None,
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
