use super::Component;
use crate::sdk::Progress;
use eyre::Result;
use eyre::WrapErr;
use eyre::ensure;
use facet::Facet;
use sha2::Digest;
use sha2::Sha256;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

/// Public names and hashes only. Never serialize an authorization token.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct Artifact {
    pub group: Component,
    pub repository: String,
    pub revision: String,
    pub name: String,
    pub size: u64,
    pub sha256: String,
}
impl Artifact {
    /// # Errors
    /// A corrupt pinned manifest prevents model discovery.
    pub fn pinned() -> Result<Vec<Self>> {
        Ok(facet_json::from_str(include_str!(
            "../../../reference/kandinsky/artifacts.json"
        ))?)
    }
    pub(super) fn verify(
        &self,
        path: &Path,
        progress: &mut Progress,
        clock: Instant,
        notify: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<()> {
        let mut file =
            File::open(path).wrap_err_with(|| format!("Cannot read {}", path.display()))?;
        ensure!(
            file.metadata()?.len() == self.size,
            "Unexpected size for {}",
            self.name
        );
        let mut hasher = Sha256::new();
        let mut buffer = vec![0; 1024 * 1024];
        let mut read = 0_u64;
        let mut next = clock.elapsed();
        loop {
            cancel.bail_if_cancelled()?;
            let n = file.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            read += n as u64;
            ensure!(read <= self.size, "Unexpected data in {}", self.name);
            progress.bytes_done += n as u64;
            hasher.update(&buffer[..n]);
            let elapsed = clock.elapsed();
            if elapsed >= next {
                progress.measure(elapsed);
                notify(progress);
                next = elapsed + Duration::from_millis(250);
            }
        }
        ensure!(
            read == self.size && format!("{:x}", hasher.finalize()) == self.sha256,
            "Mismatched SHA-256 for {}/{}",
            self.group.name(),
            self.name
        );
        progress.items_done += 1;
        progress.measure(clock.elapsed());
        notify(progress);
        Ok(())
    }
}
