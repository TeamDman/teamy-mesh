use super::Client;
use super::replace;
use super::store::read_or_default;
use crate::paths::AppHome;
use chrono::Utc;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::collections::HashSet;
use std::env::var_os;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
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

/// Include the standard user profile even when a worker or test has a
/// different spool. Resolve directories before deduplication so a second
/// path to the same reservation does not charge for the same bytes twice.
fn aggregate(profile: &Path, user: &Path, coordinator: Option<&Path>, now: i64) -> Result<u32> {
    if let Some(path) = coordinator {
        ensure!(
            path.is_absolute() && path.is_dir(),
            "TEAMY_MESH_GPU_COORDINATOR_DIR must name an existing absolute directory"
        );
    }
    let mut seen = HashSet::with_capacity(3);
    let mut total = 0_u32;
    for root in [Some(profile), Some(user), coordinator]
        .into_iter()
        .flatten()
    {
        if !root.try_exists()? {
            // A fresh default profile need not exist. A configured
            // coordinator disappearing is an admission failure.
            ensure!(Some(root) != coordinator, "Missing GPU coordinator");
            continue;
        }
        let directory = root.canonicalize()?;
        ensure!(directory.is_dir(), "Invalid GPU reservation directory");
        if seen.insert(directory.clone()) {
            let reservation: GpuReservation = read_or_default(&directory.join("gpu-pending.json"))?;
            total = total
                .checked_add(reservation.current(now))
                .ok_or_else(|| eyre::eyre!("Combined GPU reservations overflowed"))?;
        }
    }
    Ok(total)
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

    /// Total pending MiB used for admission and ongoing reserve checks.
    /// Re-read all distinct records against one timestamp on every call.
    ///
    /// # Errors
    /// Fails closed if any configured directory or reservation is invalid.
    pub fn effective_pending_gpu_mib(&self) -> Result<u32> {
        let coordinator = var_os("TEAMY_MESH_GPU_COORDINATOR_DIR").map(PathBuf::from);
        aggregate(
            self.home(),
            &AppHome::standard()?,
            coordinator.as_deref(),
            Utc::now().timestamp_millis(),
        )
    }

    /// Pending MiB published in this client profile alone.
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
    fn profiles_contribute_once_and_expire_independently() -> Result<()> {
        let scratch = tempdir()?;
        let profile = scratch.path().join("profile");
        let user = scratch.path().join("user");
        let coordinator = scratch.path().join("coordinator");
        let record = |root: &Path, pending_mib: u32, expires_utc_ms: i64| -> Result<()> {
            fs::create_dir_all(root)?;
            replace(
                &root.join("gpu-pending.json"),
                &GpuReservation {
                    pending_mib,
                    expires_utc_ms,
                },
            )
        };
        assert_eq!(aggregate(&profile, &user, None, 9)?, 0);
        assert!(!user.exists());
        record(&user, 768, 11)?;
        assert_eq!(aggregate(&profile, &user, None, 9)?, 768);
        record(&profile, 128, 10)?;
        record(&coordinator, 512, 12)?;
        assert_eq!(
            aggregate(&profile, &profile, Some(&profile.join(".")), 9)?,
            128
        );
        assert_eq!(aggregate(&profile, &user, Some(&user), 9)?, 896);
        for (now, expected) in [(9, 1408), (10, 1280), (11, 512), (12, 0)] {
            assert_eq!(
                aggregate(&profile, &user, Some(&coordinator), now)?,
                expected
            );
        }
        record(&user, u32::MAX, 11)?;
        let _ = aggregate(&profile, &user, None, 9).unwrap_err();
        fs::write(user.join("gpu-pending.json"), b"broken")?;
        let _ = aggregate(&profile, &user, None, 9).unwrap_err();
        let _ = aggregate(&profile, &profile, Some(Path::new(".")), 9).unwrap_err();
        let _ = aggregate(&profile, &profile, Some(&scratch.path().join("absent")), 9).unwrap_err();
        Ok(())
    }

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
