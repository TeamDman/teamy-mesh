use super::GpuAdmission;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;

/// Board-wide readings at admission, stage boundaries and periodic checks.
/// Other applications can enter or leave during a pass. These readings must
/// never be interpreted as memory owned or freed by the current client.
#[derive(Clone, Debug, Default, Facet, PartialEq, Eq)]
pub struct GpuBoardSamples {
    pub samples: u64,
    pub total_mib: u32,
    pub first_free_mib: u32,
    pub minimum_free_mib: u32,
    pub last_free_mib: u32,
    pub maximum_pending_mib: u32,
    /// Minimum free minus pending reservations at the *same* instant.
    pub minimum_uncommitted_mib: u32,
}

impl GpuBoardSamples {
    pub(crate) fn record(&mut self, total: u32, free: u32, pending: u32) -> Result<()> {
        let available = free
            .checked_sub(pending)
            .ok_or_else(|| eyre!("GPU pending exceeds free capacity"))?;
        ensure!(
            free <= total && available >= GpuAdmission::SAFETY_MIB,
            "Invalid GPU sample or unsafe remaining capacity"
        );
        if self.samples == 0 {
            self.total_mib = total;
            self.first_free_mib = free;
            self.minimum_free_mib = free;
            self.minimum_uncommitted_mib = available;
        }
        ensure!(self.total_mib == total, "GPU capacity changed during pass");
        self.samples = self
            .samples
            .checked_add(1)
            .ok_or_else(|| eyre!("Too many GPU samples"))?;
        self.last_free_mib = free;
        self.maximum_pending_mib = self.maximum_pending_mib.max(pending);
        self.minimum_free_mib = self.minimum_free_mib.min(free);
        self.minimum_uncommitted_mib = self.minimum_uncommitted_mib.min(available);
        Ok(())
    }

    pub(crate) fn valid(&self) -> bool {
        self.samples != 0
            && self.minimum_free_mib <= self.first_free_mib.min(self.last_free_mib)
            && self.first_free_mib.max(self.last_free_mib) <= self.total_mib
            && self.minimum_uncommitted_mib >= GpuAdmission::SAFETY_MIB
            && self.minimum_uncommitted_mib <= self.minimum_free_mib
            && self.minimum_free_mib - self.minimum_uncommitted_mib <= self.maximum_pending_mib
            && self.maximum_pending_mib <= self.total_mib - self.minimum_uncommitted_mib
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_uncommitted_capacity_on_each_reading() -> Result<()> {
        let mut board = GpuBoardSamples::default();
        assert!(!board.valid());
        board.record(24_564, 20_392, 0)?;
        board.record(24_564, 9_000, 6_000)?;
        board.record(24_564, 4_500, 128)?;
        board.record(24_564, 20_617, 0)?;
        assert!(board.valid());
        assert_eq!(board.samples, 4);
        assert_eq!(board.first_free_mib, 20_392);
        assert_eq!(board.minimum_free_mib, 4_500);
        assert_eq!(board.maximum_pending_mib, 6_000);
        assert_eq!(board.minimum_uncommitted_mib, 3_000);
        assert_eq!(board.last_free_mib, 20_617);
        let copy = board.clone();
        assert!(board.record(24_564, 2_148, 101).is_err());
        assert!(board.record(24_564, 2_148, u32::MAX).is_err());
        assert!(board.record(24_564, 24_565, 0).is_err());
        assert!(board.record(23_000, 3_000, 0).is_err());
        assert_eq!(board, copy);
        board.record(24_564, 2_148, 100)?;
        assert!(board.valid());
        board.minimum_uncommitted_mib -= 1;
        assert!(!board.valid());
        Ok(())
    }
}
