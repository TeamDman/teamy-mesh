use super::GpuBoardSamples;
use facet::Facet;

/// One timed model stage's private `PyTorch` allocator measurements.
/// This excludes driver and other processes' allocations. Stages can nest,
/// so callers must not add their peaks or increments together.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct GpuStageMemory {
    pub stage: String,
    /// Optional device-wide evidence. Separate from allocator measurements.
    #[facet(default)]
    pub board: Option<GpuBoardSamples>,
    /// Upper bound on the private CUDA allocator. Present on capped passes.
    #[facet(default)]
    pub allocator_ceiling_mib: Option<u32>,
    pub reserved_before_bytes: u64,
    pub peak_reserved_bytes: u64,
    pub incremental_reserved_bytes: u64,
    pub allocated_before_bytes: u64,
    pub peak_allocated_bytes: u64,
}
impl GpuStageMemory {
    pub(crate) fn valid(&self) -> bool {
        !self.stage.is_empty()
            && self.board.as_ref().is_none_or(GpuBoardSamples::valid)
            && self.allocator_ceiling_mib.is_none_or(|cap| {
                cap > 0 && cap <= 12_282 && self.peak_reserved_bytes <= (u64::from(cap) << 20)
            })
            && self
                .peak_reserved_bytes
                .checked_sub(self.reserved_before_bytes)
                == Some(self.incremental_reserved_bytes)
            && self.peak_allocated_bytes >= self.allocated_before_bytes
            && self.allocated_before_bytes <= self.reserved_before_bytes
            && self.peak_allocated_bytes <= self.peak_reserved_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_reuse_but_rejects_inconsistent_incremental_or_peak_readings() {
        let mut row = GpuStageMemory {
            stage: "decode".into(),
            board: None,
            allocator_ceiling_mib: None,
            reserved_before_bytes: 4096,
            peak_reserved_bytes: 4096,
            incremental_reserved_bytes: 0,
            allocated_before_bytes: 128,
            peak_allocated_bytes: 1024,
        };
        assert!(row.valid());
        row.allocator_ceiling_mib = Some(0);
        assert!(!row.valid());
        row.allocator_ceiling_mib = Some(1);
        row.peak_reserved_bytes = 1_048_577;
        row.incremental_reserved_bytes = 1_048_577 - 4096;
        assert!(!row.valid());
        row.incremental_reserved_bytes = 0;
        row.peak_reserved_bytes = 1024;
        assert!(!row.valid());
        row.peak_reserved_bytes = 8192;
        assert!(!row.valid());
        row.incremental_reserved_bytes = 4096;
        assert!(row.valid());
        row.peak_allocated_bytes = 64;
        assert!(!row.valid());
        row.peak_allocated_bytes = 8193;
        assert!(!row.valid());
        row.peak_allocated_bytes = 8192;
        row.allocated_before_bytes = 4097;
        assert!(!row.valid());
    }
}
