use super::Client;
use super::replace;
use super::store::read_or_default;
use chrono::Utc;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::fs;
use teamy_cancellation::CancellationScope;

/// One coordinator's aggregate of additional pending allocations which are
/// not yet reflected in the live GPU free-memory sample. The exclusive Teamy
/// GPU lease remains authoritative. This record cannot release that lease.
#[derive(Clone, Debug, Default, Facet, PartialEq, Eq)]
pub struct GpuReservation {
    pub pending_mib: u32,
    pub expires_utc_ms: i64,
}
impl GpuReservation {
    fn current(&self, now: i64) -> u32 {
        if self.expires_utc_ms > now {
            self.pending_mib
        } else {
            0
        }
    }
}
impl Client {
    /// Set the aggregate of external, not-yet-allocated GPU reservations.
    /// Update it as allocations land or pass zero to clear it. A detached
    /// worker reloads this profile-local value at each admission check.
    ///
    /// # Errors
    /// Fails on an invalid expiry, cancellation or a profile I/O error.
    pub fn reserve_gpu(
        &self,
        pending_mib: u32,
        seconds: u32,
        cancel: &CancellationScope,
    ) -> Result<GpuReservation> {
        cancel.bail_if_cancelled()?;
        ensure!(
            pending_mib == 0 || (1..=3600).contains(&seconds),
            "A GPU reservation needs a lifetime of 1 to 3600 seconds"
        );
        fs::create_dir_all(self.home())?;
        let _gate = self.gate(cancel)?;
        let expires_utc_ms = if pending_mib == 0 {
            0
        } else {
            Utc::now().timestamp_millis() + i64::from(seconds) * 1000
        };
        let value = GpuReservation {
            pending_mib,
            expires_utc_ms,
        };
        replace(&self.home().join("gpu-pending.json"), &value)?;
        Ok(value)
    }

    /// # Errors
    /// Fails closed if the profile contains an unreadable reservation.
    pub fn pending_gpu_mib(&self) -> Result<u32> {
        let reservation: GpuReservation = read_or_default(&self.home().join("gpu-pending.json"))?;
        Ok(reservation.current(Utc::now().timestamp_millis()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    use tempfile::tempdir;

    #[test]
    fn later_processes_observe_reservations_and_expiry() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let root = tempdir()?;
            let holder = Client::at(root.path())?;
            let reader = Client::at(root.path())?;
            assert_eq!(reader.pending_gpu_mib()?, 0);
            let note = holder.reserve_gpu(512, 120, &scope)?;
            assert_eq!(reader.pending_gpu_mib()?, 512);
            assert_eq!(note.current(note.expires_utc_ms - 1), 512);
            assert_eq!(note.current(note.expires_utc_ms), 0);
            let _ = holder.reserve_gpu(42, 0, &scope).unwrap_err();
            let _ = holder.reserve_gpu(0, 0, &scope)?;
            assert_eq!(reader.pending_gpu_mib()?, 0);
            fs::write(root.path().join("gpu-pending.json"), b"broken")?;
            let _ = reader.pending_gpu_mib().unwrap_err();
            Ok(())
        })
    }
}
