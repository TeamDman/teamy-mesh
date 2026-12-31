use super::super::warp::Warp;
use super::decoder::Decoder;
use super::voxel_level::VoxelLevel;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const INDEX: (Kind, Device) = (Kind::Int, Device::Cuda(0));

pub(super) struct Lattice {
    pub(super) side: i64,
    pub(super) point_keys: Tensor,
    pub(super) point_bits: Tensor,
    pub(super) point_rank: Tensor,
    pub(super) corner_bits: Tensor,
    pub(super) corner_rank: Tensor,
    pub(super) codes: Tensor,
}

impl Lattice {
    pub(super) fn resolution(&self) -> i64 {
        match self.side {
            512 => 512,
            _ => 2048,
        }
    }
    pub(super) fn descriptor(&self, items: i64) -> Result<[i64; 4]> {
        ensure!(
            self.corner_bits.size1()? == self.corner_rank.size1()?
                && self.corner_bits.size1()? == ((self.resolution() + 1).pow(3) + 31) / 32,
            "Inconsistent corner index"
        );
        Ok([
            self.side,
            items,
            self.point_keys.size1()?,
            self.codes.size1()?,
        ])
    }
    pub(super) fn ranks(kernel: &Warp, bits: &Tensor, side: i64, n: i64) -> Result<(Tensor, i64)> {
        ensure!(bits.kind() == Kind::Int, "Invalid packed lattice");
        let words = bits.size1()?;
        let counts = Tensor::f_empty([words], INDEX)?;
        // SAFETY: each thread reads and writes one aligned 32-bit word.
        unsafe { kernel.field_call(1, [side, words, n, 0], &[bits, &counts]) }?;
        let rank = counts.f_cumsum(0, Kind::Int)?.f_contiguous()?;
        let total = rank.f_int64_value(&[words - 1])?;
        Ok((rank, total))
    }

    pub(super) fn build(
        level: VoxelLevel,
        decoder: &Decoder<'_>,
        cancel: &CancellationScope,
    ) -> Result<(Self, Tensor)> {
        let VoxelLevel { keys, state, side } = level;
        let n = keys.size1()?;
        let resolution: i64 = if side == 512 { 512 } else { 2048 };
        ensure!(
            matches!(side, 512 | 1024)
                && (16..=12_000_000).contains(&n)
                && keys.kind() == Kind::Int
                && state.size2()? == (n, 96)
                && state.kind() == Kind::Half,
            "Invalid terminal sparse grid"
        );
        // Allocate the contiguous FP16 projection before building the
        // corner bitsets, prefix sums and output codes. They do not depend
        // on the state, so it can retire here without any extra rounding.
        decoder
            .pass
            .before("Kandinsky3D field projection", cancel)?;
        decoder.pass.trim(cancel)?;
        let kv = decoder.key_values(&state, cancel)?;
        drop(state);
        decoder.pass.trim(cancel)?;
        decoder.pass.before("Kandinsky3D corner indexing", cancel)?;
        let words = ((resolution + 1).pow(3) + 31) / 32;
        let point_bits = Tensor::f_zeros([side.pow(3) / 32], INDEX)?;
        let corner_bits = Tensor::f_zeros([words], INDEX)?;
        let kernel = &decoder.kernel;
        // SAFETY: n point keys. Masks cover all point keys and every
        // in-bounds corner. Invalid keys cannot index the masks.
        unsafe { kernel.field_call(0, [side, n, n, 0], &[&keys, &point_bits, &corner_bits]) }?;
        decoder.pass.block(cancel)?;
        let (point_rank, unique) = Self::ranks(kernel, &point_bits, side, n)?;
        ensure!(unique == n, "Repeated or invalid sparse point");
        let (corner_rank, count) = Self::ranks(kernel, &corner_bits, side, n)?;
        ensure!(
            (1..=180_000_000).contains(&count),
            "Unsupported number of unique field queries: {count}"
        );
        decoder.pass.block(cancel)?;
        let codes = Tensor::f_empty([count], (Kind::Int64, Device::Cuda(0)))?;
        // SAFETY: the inclusive rank and bitset are equally sized and
        // the destination has exactly their total number of occupied keys.
        unsafe {
            kernel.field_call(
                2,
                [side, words, n, count],
                &[&corner_bits, &corner_rank, &codes],
            )
        }?;
        decoder.pass.block(cancel)?;
        Ok((
            Self {
                side,
                point_keys: keys,
                point_bits,
                point_rank,
                corner_bits,
                corner_rank,
                codes,
            },
            kv,
        ))
    }
}
