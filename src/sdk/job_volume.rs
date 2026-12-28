use super::Client;
use super::JobId;
use crate::file_io;
use crate::preview::Volume;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Digest of a decoded native occupancy grid. It describes intermediate
/// support cells, independent of sampling progress and final mesh topology.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct JobVolume {
    pub side: u8,
    pub occupied: usize,
    pub sha256: String,
}
impl JobVolume {
    pub(crate) fn read(path: &Path, cancel: &CancellationScope) -> Result<(Self, Vec<u8>)> {
        let mask = file_io::read_limited(path, 64 * 64 * 64, cancel)?;
        let (side, limit) = match mask.len() {
            32768 => (32, 16000),
            262_144 => (64, 32768),
            _ => return Err(eyre::eyre!("Expected a 32³ or 64³ u8 occupancy grid")),
        };
        ensure!(mask.iter().all(|&b| b <= 1), "Invalid occupancy flag");
        let occupied = mask.iter().copied().map(usize::from).sum::<usize>();
        ensure!(
            (1..=limit).contains(&occupied),
            "Expected 1 to {limit} occupied cells"
        );
        let sha256 = file_io::digest(&mask, cancel)?;
        Ok((
            Self {
                side,
                occupied,
                sha256,
            },
            mask,
        ))
    }
    fn filename(&self) -> String {
        format!("occupancy-{}.u8", self.side)
    }

    #[cfg(feature = "native-encoder")]
    pub(crate) fn save(path: &Path, directory: &Path, cancel: &CancellationScope) -> Result<Self> {
        let (receipt, mask) = Self::read(path, cancel)?;
        file_io::write_new(&directory.join(receipt.filename()), &mask, cancel)?;
        Ok(receipt)
    }

    pub(crate) fn verify(
        &self,
        client: &Client,
        id: &JobId,
        cancel: &CancellationScope,
    ) -> Result<Volume> {
        ensure!(matches!(self.side, 32 | 64), "Unsupported grid size");
        let path = client.job_dir(id)?.join(self.filename());
        let volume = Volume::open(&path, cancel)?;
        ensure!(
            volume.receipt() == self,
            "Occupancy preview disagrees with its recorded digest or dimensions"
        );
        Ok(volume)
    }
}
impl Client {
    /// Open the latest recorded occupancy grid, even after a later step was cancelled.
    ///
    /// # Errors
    /// Returns an error on an unavailable or changed grid, invalid job or cancellation.
    pub fn volume(&self, id: &JobId, cancel: &CancellationScope) -> Result<Volume> {
        cancel.bail_if_cancelled()?;
        self.status(id)?
            .volume
            .ok_or_else(|| eyre!("No occupancy grid is available for this job"))?
            .verify(self, id, cancel)
    }
}
