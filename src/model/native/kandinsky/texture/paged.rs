//! Read deferred blocks from authenticated, write-locked handles. Only
//! converted BF16 tensors may be retained, never an extra disk checkpoint.
use super::super::super::cuda_pass::CudaPass;
use super::super::super::runtime::available_memory;
use super::super::parameters::Parameters;
use super::GPU;
use super::LOW;
use super::host_cache::HostCache;
use crate::model::TensorInfo;
use crate::sdk::TextureCache;
use crate::sdk::TextureTransfer;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::cell::RefCell;
use std::fs::File;
use std::io::Read;
use std::io::Seek;
use std::io::SeekFrom;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

#[derive(Default)]
pub(super) struct Paged {
    cache: RefCell<HostCache>,
    steps: u16,
    files: Vec<File>,
    scratch: RefCell<Vec<u8>>,
    blocks: [Vec<(usize, TensorInfo)>; 28],
}
fn key(name: &str) -> Option<(usize, &str)> {
    let (index, field) = name.strip_prefix("transformer_blocks.")?.split_once('.')?;
    Some((index.parse().ok()?, field))
}
impl Paged {
    pub(super) fn new(policy: TextureCache, steps: u16) -> Self {
        Self {
            steps,
            cache: RefCell::new(HostCache::new(policy)),
            ..Self::default()
        }
    }
    pub(super) fn traffic(&self) -> Result<TextureTransfer> {
        Ok(self.cache.try_borrow()?.traffic)
    }
    pub(super) fn verify(&self) -> Result<()> {
        for (index, rows) in self.blocks.iter().enumerate() {
            if index < 18 {
                ensure!(rows.is_empty(), "Unexpected deferred prefix");
            } else {
                let bytes = rows.iter().map(|(_, r)| r.length).sum::<usize>();
                ensure!(
                    rows.len() == 14 && u64::try_from(bytes)? == 2 * TextureTransfer::BLOCK_BYTES,
                    "Unexpected size for deferred block {index}"
                );
            }
        }
        Ok(())
    }
    pub(super) fn defer(name: &str) -> bool {
        // 18 × 432.16 MiB + 49.54 MiB shared. Leave room under the
        // 12,240 MiB cap for attention, activations and one temporary block.
        key(name).is_some_and(|(i, _)| i >= 18)
    }
    pub(super) fn count(&self, i: usize) -> usize {
        self.blocks[i].len()
    }
    pub(super) fn add(&mut self, file: File, delayed: Vec<TensorInfo>) -> Result<()> {
        if delayed.is_empty() {
            return Ok(());
        }
        let index = self.files.len();
        self.files.push(file);
        for mut row in delayed {
            let (i, field) = key(&row.name).ok_or_else(|| eyre!("Missing deferred block"))?;
            ensure!(i < 28, "Invalid deferred block");
            row.name = field.to_string();
            let buffer = self.scratch.get_mut();
            if row.length > buffer.len() {
                *buffer = vec![0; row.length];
            }
            self.blocks[i].push((index, row));
        }
        Ok(())
    }
    fn read(&self, index: usize, row: &TensorInfo, cancel: &CancellationScope) -> Result<Tensor> {
        // Reuse scratch space and fill every byte before converting.
        let mut storage = self.scratch.try_borrow_mut()?;
        let mut file = &self.files[index];
        file.seek(SeekFrom::Start(u64::try_from(row.offset)?))?;
        let raw = &mut storage[..row.length];
        for chunk in raw.chunks_mut(1024 * 1024) {
            cancel.bail_if_cancelled()?;
            file.read_exact(chunk)?;
        }
        let dims = row
            .shape
            .iter()
            .copied()
            .map(i64::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Tensor::f_from_data_size(raw, &dims, Kind::Float)?.f_to_kind(LOW)?)
    }
    pub(super) fn transfer(
        &self,
        layer: usize,
        target: &mut Parameters,
        pass: &CudaPass,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let mut cache = self.cache.try_borrow_mut()?;
        let free = available_memory()?;
        cache.monitor(free);
        let rows = &self.blocks[layer];
        if rows.is_empty() {
            return Ok(());
        }
        let hit = !cache.block(layer).is_empty();
        // A resumed last step has no subsequent consumer. Never allocate
        // host retention just before dropping the bank.
        let step = cache.traffic.uploaded_bytes / TextureTransfer::STEP_BYTES;
        let keep = !hit && step + 1 < u64::from(self.steps) && cache.admit(free);
        let mut prepared = Vec::new();
        for (slot, (index, row)) in rows.iter().enumerate() {
            pass.monitor(cancel)?;
            let bytes = u64::try_from(row.length)?;
            let value = if hit {
                cache.block(layer)[slot].shallow_clone()
            } else {
                let value = self.read(*index, row, cancel)?;
                cache.traffic.file_read_bytes += bytes;
                value
            };
            pass.monitor(cancel)?;
            ensure!(
                target
                    .tensors
                    .insert(row.name.clone(), value.f_to_device(GPU)?)
                    .is_none(),
                "Repeated deferred tensor"
            );
            cache.traffic.uploaded_bytes += bytes / 2;
            if keep {
                prepared.push(value);
            }
        }
        if hit {
            cache.traffic.block_hits += 1;
        } else if keep {
            cache.retain(layer, prepared);
        }
        Ok(())
    }
}
