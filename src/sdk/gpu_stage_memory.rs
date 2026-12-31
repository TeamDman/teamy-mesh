use super::AttentionLayout;
use super::FlowTransfer;
use super::GpuBoardSamples;
use super::TextureTransfer;
use facet::Facet;

/// One timed model stage's private `PyTorch` allocator measurements.
/// This excludes driver and other processes' allocations. Stages can nest,
/// so callers must not add their peaks or increments together.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct GpuStageMemory {
    pub stage: String,
    /// On session jobs, the child ID checked against the worker’s owned handle.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub session_pid: Option<u32>,
    /// Host cache and upload counters on supervised Turbo sampler passes.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub flow_transfer: Option<FlowTransfer>,
    /// Cumulative transfers during a Kandinsky texture pass, separate from its peak.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub texture_transfer: Option<TextureTransfer>,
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
    /// Logical size of one block’s resident query, key and value pages.
    /// Already included in the allocator peak. Absent on uncached stages.
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub attention_cache_bytes: Option<u64>,
    /// Logical size of one BF16 hidden state kept in separate device pages.
    /// Already counted in peak usage, without transient projections or copies.
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub residual_page_bytes: Option<u64>,
    /// Present for device-cached streamed attention, absent in older records.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub attention_layout: Option<AttentionLayout>,
}
impl GpuStageMemory {
    pub(crate) const QKV_ROW_BYTES: u64 = 3 * 12 * 128 * 2;

    pub(crate) fn valid(&self) -> bool {
        !self.stage.is_empty()
            && self
                .session_pid
                .is_none_or(|pid| pid > 0 && self.allocator_ceiling_mib.is_some())
            && self.texture_transfer.is_none_or(|data| {
                self.allocator_ceiling_mib.is_some()
                    && data.valid(&self.stage)
                    && self.peak_allocated_bytes >= TextureTransfer::BLOCK_BYTES
            })
            && self.flow_transfer.is_none_or(|data| {
                self.allocator_ceiling_mib.is_some()
                    && data.valid(&self.stage)
                    && data.uploaded_bytes <= self.peak_allocated_bytes
            })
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
            && self.attention_layout.is_none_or(|layout| {
                self.attention_cache_bytes.is_some()
                    && self.residual_page_bytes.is_some() == layout.keeps_residual()
            })
            && self.residual_page_bytes.is_none_or(|residual| {
                self.attention_cache_bytes.is_some_and(|qkv| {
                    residual.checked_mul(3) == Some(qkv)
                        && residual.saturating_add(qkv) <= self.peak_allocated_bytes
                })
            })
            && self.attention_cache_bytes.is_none_or(|size| {
                matches!(self.stage.as_str(), "Shape1024" | "Texture")
                    && self.allocator_ceiling_mib.is_some()
                    && size > 0
                    && size <= self.peak_allocated_bytes
                    && size.is_multiple_of(Self::QKV_ROW_BYTES)
                    && size / Self::QKV_ROW_BYTES <= 13_469
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_cache_must_fit_in_the_reported_high_resolution_pass() {
        let mut row = GpuStageMemory {
            stage: "Shape1024".into(),
            board: None,
            allocator_ceiling_mib: Some(5120),
            reserved_before_bytes: 0,
            peak_reserved_bytes: 256 << 20,
            incremental_reserved_bytes: 256 << 20,
            allocated_before_bytes: 0,
            peak_allocated_bytes: 125 << 20,
            attention_cache_bytes: Some(13469 * GpuStageMemory::QKV_ROW_BYTES),
            residual_page_bytes: None,
            attention_layout: None,
            session_pid: None,
            flow_transfer: None,
            texture_transfer: None,
        };
        assert!(row.valid());
        row.residual_page_bytes = Some(13469 * 1536 * 2);
        assert!(!row.valid());
        row.peak_allocated_bytes = 160 << 20;
        assert!(row.valid());
        for layout in [AttentionLayout::Packed, AttentionLayout::Batched] {
            row.attention_layout = Some(layout);
            assert!(row.valid());
        }
        row.attention_layout = Some(AttentionLayout::Qkv);
        assert!(!row.valid());
        row.attention_layout = None;
        row.residual_page_bytes = Some(u64::MAX);
        assert!(!row.valid());
        row.residual_page_bytes = None;
        row.peak_allocated_bytes = 125 << 20;
        row.attention_cache_bytes = Some(13470 * GpuStageMemory::QKV_ROW_BYTES);
        assert!(!row.valid());
        row.attention_cache_bytes = Some(7);
        assert!(!row.valid());
        row.attention_cache_bytes = Some(13422 * GpuStageMemory::QKV_ROW_BYTES);
        row.peak_allocated_bytes = 64 << 20;
        assert!(!row.valid());
        row.peak_allocated_bytes = 125 << 20;
        "Structure".clone_into(&mut row.stage);
        assert!(!row.valid());
    }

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
            attention_cache_bytes: None,
            residual_page_bytes: None,
            attention_layout: None,
            session_pid: None,
            flow_transfer: None,
            texture_transfer: None,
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
