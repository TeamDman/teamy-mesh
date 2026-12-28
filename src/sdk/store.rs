//! Private per-profile spool. The OS lock ties ownership to a live process, not an integer PID.
use eyre::Result;
use eyre::WrapErr;
use facet::Facet;
use std::fs::File;
use std::fs::TryLockError;
use std::fs::{self};
use std::io;
use std::io::Write;
use std::path::Path;
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;
use uuid::Uuid;

pub(crate) fn read_record<T: for<'a> Facet<'a>>(path: &Path) -> Result<T> {
    let bytes =
        retry_sharing(|| fs::read(path)).wrap_err_with(|| format!("Reading {}", path.display()))?;
    facet_json::from_slice(&bytes).wrap_err_with(|| format!("Decoding {}", path.display()))
}

pub(crate) fn read_or_default<T: for<'a> Facet<'a> + Default>(path: &Path) -> Result<T> {
    if retry_sharing(|| path.try_exists())? {
        read_record(path)
    } else {
        Ok(T::default())
    }
}

pub(crate) fn replace<T: Facet<'static>>(path: &Path, value: &T) -> Result<()> {
    let tmp = path.with_extension(format!("{}.partial", Uuid::new_v4().simple()));
    let mut file =
        File::create_new(&tmp).wrap_err_with(|| format!("Staging {}", path.display()))?;
    let outcome = (|| -> Result<()> {
        facet_json::to_writer_std(&mut file, value)?;
        file.flush()?;
        drop(file);
        // Windows may transiently reject replacement when a reader or indexer
        // holds the previous version open. Only retry sharing and access errors.
        retry_sharing(|| fs::rename(&tmp, path))
            .wrap_err_with(|| format!("Publishing {}", path.display()))?;
        Ok(())
    })();
    if outcome.is_err()
        && let Err(error) = fs::remove_file(&tmp)
    {
        tracing::warn!(%error,"Staging record cleanup failed");
    }
    outcome
}

pub(crate) fn retry_sharing<T>(mut io: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let start = Instant::now();
    loop {
        match io() {
            Err(error)
                if cfg!(windows)
                    && matches!(error.raw_os_error(), Some(5 | 32 | 33))
                    && start.elapsed() < Duration::from_secs(2) =>
            {
                thread::sleep(Duration::from_millis(25));
            }
            result => return result,
        }
    }
}

// Shared probes don't impersonate live workers to one another. Only the
// exclusive lease held throughout the owner's lifetime counts as live.
pub(crate) fn owner_alive(path: &Path) -> Result<bool> {
    let file = match retry_sharing(|| File::open(path)) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    match file.try_lock_shared() {
        Ok(()) => Ok(false),
        Err(TryLockError::WouldBlock) => Ok(true),
        Err(TryLockError::Error(error)) => Err(error.into()),
    }
}

pub(crate) fn take_lease(path: &Path, cancel: &CancellationScope) -> Result<Option<File>> {
    // Startup can race a reader holding the shared probe for a few microseconds.
    let start = Instant::now();
    loop {
        cancel.bail_if_cancelled()?;
        if let Some(lease) = try_acquire(path)? {
            return Ok(Some(lease));
        }
        if start.elapsed() >= Duration::from_millis(250) {
            return Ok(None);
        }
        thread::sleep(Duration::from_millis(10));
    }
}

pub(crate) fn try_acquire(path: &Path) -> Result<Option<File>> {
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .wrap_err_with(|| format!("Opening lock {}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) => Err(e.into()),
    }
}
pub(crate) fn acquire(path: &Path, cancel: &CancellationScope) -> Result<File> {
    loop {
        cancel.bail_if_cancelled()?;
        if let Some(lock) = try_acquire(path)? {
            return Ok(lock);
        }
        thread::sleep(Duration::from_millis(25));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    use tempfile::tempdir;

    #[test]
    fn other_readers_do_not_look_like_live_owners() -> Result<()> {
        let root = tempdir()?;
        let path = root.path().join("owner.lock");
        assert!(!owner_alive(&path)?);
        drop(File::create_new(&path)?);
        let probe = File::open(&path)?;
        probe.try_lock_shared()?;
        assert!(!owner_alive(&path)?);
        thread::scope(|pool| -> Result<()> {
            let _reader = pool.spawn(move || {
                thread::sleep(Duration::from_millis(30));
                drop(probe);
            });
            let lease = CancellationToken::new().with_scope(|scope| take_lease(&path, &scope))?;
            assert!(lease.is_some());
            assert!(owner_alive(&path)?);
            drop(lease);
            assert!(!owner_alive(&path)?);
            Ok(())
        })
    }
}
