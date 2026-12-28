use eyre::Result;
use eyre::WrapErr;
use eyre::ensure;
use sha2::Digest;
use sha2::Sha256;
use std::fs::File;
use std::fs::{self};
use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::path::absolute;
use teamy_cancellation::CancellationScope;
use uuid::Uuid;

pub(crate) fn digest(bytes: &[u8], cancel: &CancellationScope) -> Result<String> {
    cancel.bail_if_cancelled()?;
    let mut hash = Sha256::new();
    for part in bytes.chunks(256 * 1024) {
        cancel.bail_if_cancelled()?;
        hash.update(part);
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub(crate) fn read(path: &Path, cancel: &CancellationScope) -> Result<Vec<u8>> {
    read_limited(path, 512 * 1024 * 1024, cancel)
}
pub(crate) fn read_limited(
    path: &Path,
    limit: usize,
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    read_observed(path, limit, |_| Ok(()), cancel)
}

pub(crate) fn read_observed(
    path: &Path,
    limit: usize,
    mut observed: impl FnMut(u64) -> Result<()>,
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    cancel.bail_if_cancelled()?;
    let mut f = File::open(path).wrap_err_with(|| format!("Opening {}", path.display()))?;
    let meta = f.metadata()?;
    ensure!(
        meta.is_file(),
        "Expected a regular file at {}",
        path.display()
    );
    ensure!(
        meta.len() <= u64::try_from(limit)?,
        "Input exceeds the {limit}-byte transfer budget"
    );
    let mut bytes = Vec::new();
    let mut chunk = vec![0; 256 * 1024];
    loop {
        cancel.bail_if_cancelled()?;
        let n = f.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        ensure!(
            n <= limit.saturating_sub(bytes.len()),
            "Source grew beyond the transfer budget"
        );
        bytes.try_reserve(n)?;
        bytes.extend_from_slice(&chunk[..n]);
        observed(u64::try_from(bytes.len())?)?;
    }
    Ok(bytes)
}

pub(crate) fn write_new(
    path: &Path,
    contents: &[u8],
    cancel: &CancellationScope,
) -> Result<PathBuf> {
    cancel.bail_if_cancelled()?;
    let absolute = absolute(path)?;
    let parent = absolute
        .parent()
        .ok_or_else(|| eyre::eyre!("Missing destination parent"))?;
    fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(".mesh-{}.partial", Uuid::new_v4().simple()));
    let mut file = File::create_new(&tmp)?;
    let operation = (|| -> Result<()> {
        for part in contents.chunks(256 * 1024) {
            cancel.bail_if_cancelled()?;
            file.write_all(part)?;
        }
        file.sync_all()?;
        drop(file);
        cancel.bail_if_cancelled()?;
        // Publish atomically without replacing a pre-existing destination.
        fs::hard_link(&tmp,&absolute).wrap_err_with(||format!("Cannot create {} without overwrite. Choose a new filename on a volume supporting hard links",absolute.display()))?;
        Ok(())
    })();
    if let Err(error) = fs::remove_file(&tmp) {
        tracing::warn!(?tmp,%error,"Staging cleanup failed");
    }
    operation?;
    Ok(absolute)
}
