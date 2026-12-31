use crate::sdk::TextureCache;
use crate::sdk::TextureTransfer;
use tch::Tensor;

// This cache is owned by one sampling pass. Free is the smaller of
// available physical memory and uncommitted capacity on Windows.
const RESERVE: u64 = 12 << 30;
const EVICT: u64 = 10 << 30;

#[derive(Default)]
pub(super) struct HostCache {
    pub(super) traffic: TextureTransfer,
    blocks: [Vec<Tensor>; 28],
    held: u64,
}

impl HostCache {
    pub(super) fn new(policy: TextureCache) -> Self {
        Self {
            traffic: TextureTransfer {
                policy,
                ..TextureTransfer::default()
            },
            ..Self::default()
        }
    }

    pub(super) fn monitor(&mut self, free: u64) {
        if self.held != 0 && free < EVICT {
            for block in &mut self.blocks {
                block.clear();
            }
            self.held = 0;
            // Avoid repeated eviction and allocation under fluctuating load.
            self.traffic.released = true;
        }
    }

    pub(super) fn admit(&self, free: u64) -> bool {
        self.traffic.policy == TextureCache::Auto
            && !self.traffic.released
            && self.held < TextureTransfer::STEP_BYTES
            && free >= RESERVE + TextureTransfer::BLOCK_BYTES
    }

    pub(super) fn block(&self, layer: usize) -> &[Tensor] {
        &self.blocks[layer]
    }

    pub(super) fn retain(&mut self, layer: usize, weights: Vec<Tensor>) {
        self.held += TextureTransfer::BLOCK_BYTES;
        self.traffic.peak_host_bytes = self.held.max(self.traffic.peak_host_bytes);
        self.blocks[layer] = weights;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eyre::Result;
    use tch::Device;
    use tch::Kind;

    #[test]
    fn respects_free_memory_and_does_not_churn_after_eviction() -> Result<()> {
        let mut cache = HostCache::new(TextureCache::Auto);
        assert!(!HostCache::new(TextureCache::Stream).admit(u64::MAX));
        let threshold = RESERVE + TextureTransfer::BLOCK_BYTES;
        assert!(!cache.admit(threshold - 1));
        assert!(cache.admit(threshold));
        // The policy counts one logical block. A tiny tensor is enough
        // to exercise the ownership and eviction path without CUDA.
        let tensor = Tensor::f_zeros([1], (Kind::BFloat16, Device::Cpu))?;
        cache.retain(18, vec![tensor]);
        cache.monitor(EVICT);
        assert_eq!(cache.block(18).len(), 1);
        cache.monitor(EVICT - 1);
        assert_eq!(cache.block(18).len(), 0);
        assert_eq!(cache.held, 0);
        assert!(cache.traffic.released);
        assert_eq!(cache.traffic.peak_host_bytes, TextureTransfer::BLOCK_BYTES);
        assert!(!cache.admit(u64::MAX));
        Ok(())
    }
}
