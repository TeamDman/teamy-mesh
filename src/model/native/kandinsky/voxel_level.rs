use super::decoder::Decoder;
use super::grid::Grid;
use super::trace::Trace;
use crate::model::kandinsky::Flow;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct VoxelLevel {
    pub(super) keys: Tensor,
    pub(super) state: Tensor,
    pub(super) side: i64,
}
impl VoxelLevel {
    pub(super) fn original(coords: &Tensor, state: Tensor, side: i64) -> Result<Self> {
        let n = coords.size2()?.0;
        ensure!(
            state.size2()? == (n, 768) && matches!(side, 64 | 128),
            "Invalid base voxel grid"
        );
        let keys = coords
            .f_select(1, 0)?
            .f_mul_scalar(side)?
            .f_add(&coords.f_select(1, 1)?)?
            .f_mul_scalar(side)?
            .f_add(&coords.f_select(1, 2)?)?
            .f_to_kind(Kind::Int)?
            .f_contiguous()?;
        Ok(Self { keys, state, side })
    }
    pub(super) fn observe(
        &self,
        trace: &mut Trace<'_>,
        part: &str,
        cancel: &CancellationScope,
    ) -> Result<()> {
        if !trace.tracing() {
            return Ok(());
        }
        let len = self.keys.size1()?;
        let idx = Tensor::f_from_slice(&[0, len / 2, len - 1])?.f_to_device(Device::Cuda(0))?;
        let sample = self.keys.f_index_select(0, &idx)?;
        let zero = sample.f_zeros_like()?;
        let x = sample.f_floor_divide_scalar(self.side * self.side)?;
        let y = sample
            .f_floor_divide_scalar(self.side)?
            .f_remainder(self.side)?;
        let z = sample.f_remainder(self.side)?;
        let bxyz = Tensor::f_stack(&[zero, x, y, z], 1)?;
        trace.record(&format!("{part}_sparse_coords"), &bxyz, false, cancel)?;
        trace.sample(part, "sparse_features", &self.state, cancel)
    }
    fn project(
        &self,
        decoder: &Decoder<'_>,
        grid: &Grid,
        mask: &Tensor,
        level: u8,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let (n, parent_width) = self.state.size2()?;
        let width = parent_width / 2;
        let mut output = Tensor::f_zeros([grid.len(), width], (Kind::Half, Device::Cuda(0)))?;
        let root = format!("upsampler.ups.{level}");
        // The leading dimension affects the matmul algorithm selected by
        // LibTorch. Retain the complete parent projection up to a 3.75 GiB
        // FP16 workspace. Scatter it in short cancellable device launches.
        let tile = (15_i64 << 28) / (16 * width);
        for start in (0..n).step_by(usize::try_from(tile)?) {
            decoder.pass.monitor(cancel)?;
            let count = (n - start).min(tile);
            let parent = self.state.f_narrow(0, start, count)?;
            let mut children = decoder
                .linear(&parent, &root, true)?
                .f_view([count, 8, width])?;
            let skip = decoder.linear(&parent, &format!("{root}.skip"), false)?;
            let _ = children.f_add_(&skip.f_unsqueeze(1)?)?;
            drop(skip);
            for offset in (0..count).step_by(32768) {
                decoder.pass.monitor(cancel)?;
                let rows = (count - offset).min(32768);
                grid.scatter(
                    &decoder.kernel,
                    &self.keys.f_narrow(0, start + offset, rows)?,
                    &mask.f_narrow(0, start + offset, rows)?,
                    &children.f_narrow(0, offset, rows)?,
                    &mut output,
                )?;
            }
        }
        Ok(output)
    }
    fn projected_rows(&self, active: &Tensor, keys: &Tensor, side: i64) -> Result<Tensor> {
        let selected = active.f_nonzero()?;
        let p = self.keys.f_index_select(0, &selected.f_select(1, 0)?)?;
        let parents = [
            p.f_floor_divide_scalar(self.side * self.side)?,
            p.f_floor_divide_scalar(self.side)?.f_remainder(self.side)?,
            p.f_remainder(self.side)?,
        ];
        let offset = selected.f_select(1, 1)?.f_to_kind(Kind::Int)?;
        let mut code = offset.f_zeros_like()?;
        for (xyz, step) in parents.iter().zip([4, 2, 1]) {
            code = code
                .f_mul_scalar(side)?
                .f_add(&xyz.f_mul_scalar(2)?)?
                .f_add(&offset.f_floor_divide_scalar(step)?.f_remainder(2)?)?;
        }
        let n = code.size1()?;
        let sample = Tensor::f_from_slice(&[0, n / 2, n - 1])?.f_to_device(Device::Cuda(0))?;
        let wanted = code.f_sort(0, false)?.0.f_index_select(0, &sample)?;
        let found = wanted.f_searchsorted(keys, true, false, "left", None::<&Tensor>)?;
        ensure!(
            found.f_max()?.f_int64_value(&[])? < keys.size1()?
                && wanted.f_equal(&keys.f_index_select(0, &found)?)?,
            "Invalid sparse child position"
        );
        Ok(found)
    }
    fn expand(
        self,
        decoder: &Decoder<'_>,
        logits: &Tensor,
        level: u8,
        trace: &mut Trace<'_>,
        cancel: &CancellationScope,
    ) -> Result<(Self, Tensor)> {
        let side = self.side * 2;
        let (rows, channels) = self.state.size2()?;
        ensure!(
            (1..=3).contains(&level)
                && channels == 768 >> (level - 1)
                && logits.size2()? == (rows, 8),
            "Invalid pyramid features"
        );
        let active = logits.f_gt(0.)?.f_contiguous()?;
        let selected = active.f_count_nonzero(None)?.f_int64_value(&[])?;
        let capacity = match decoder.stage {
            Flow::Coarse => [1_600_000, 4_800_000, 16_000_000],
            Flow::Detail => [1_200_000, 4_800_000, 19_200_000],
        }[usize::from(level - 1)];
        ensure!(
            (1..=capacity).contains(&selected),
            "Pruning returned {selected} children at level {level}"
        );
        let limit = [1_250_000, 4_250_000, 12_000_000][usize::from(level - 1)];
        let grid = Grid::new(&decoder.kernel, side, &self.keys, &active, limit, cancel)?;
        let keys = grid.keys(&decoder.kernel)?;
        let state = self.project(decoder, &grid, &active, level, cancel)?;
        if trace.tracing() {
            let indices = self.projected_rows(&active, &keys, side)?;
            let part = match decoder.stage {
                Flow::Coarse => "anchors",
                Flow::Detail => "decode",
            };
            trace.record(
                &format!("{part}_up_{level}"),
                &state.f_index_select(0, &indices)?,
                false,
                cancel,
            )?;
        }
        drop((self, active));
        decoder.pass.block(cancel)?;
        let neighbors = grid.neighbors(&decoder.kernel, &keys)?;
        Ok((Self { keys, state, side }, neighbors))
    }
    fn prune(
        &self,
        decoder: &Decoder<'_>,
        level: u8,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let n = self.keys.size1()?;
        let mut chunks = Vec::new();
        for start in (0..n).step_by(262_144) {
            let input = self.state.f_narrow(0, start, (n - start).min(262_144))?;
            chunks.push(decoder.prune(&input, level, cancel)?);
        }
        let logits = Tensor::f_cat(&chunks, 0)?;
        ensure!(
            logits.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Nonfinite refinement values"
        );
        Ok(logits)
    }
    pub(super) fn pyramid(
        mut self,
        decoder: &Decoder<'_>,
        mut logits: Tensor,
        levels: u8,
        trace: &mut Trace<'_>,
        notify: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        for level in 1..=levels {
            decoder
                .pass
                .before("Kandinsky3D geometry refinement", cancel)?;
            let (mut expanded, neighbors) = self.expand(decoder, &logits, level, trace, cancel)?;
            drop(logits);
            let rows = expanded.keys.size1()?;
            let blocks = if level == 3 { 2 } else { 4 };
            let mut report = Progress {
                phase: format!(
                    "Kandinsky3D {} refinement at {}³ · {rows} voxels",
                    decoder.stage.name(),
                    expanded.side
                ),
                items_total: Some(blocks),
                eta_basis: EtaBasis::Items,
                ..Progress::default()
            };
            let start = Instant::now();
            notify(&report);
            for block in 0..blocks {
                let root = format!("upsampler.up_blocks.{level}.{block}");
                expanded.residual(decoder, &neighbors, &root, cancel)?;
                decoder.pass.block(cancel)?;
                report.items_done += 1;
                report.measure(start.elapsed());
                notify(&report);
            }
            drop(neighbors);
            if level == levels {
                return Ok(expanded);
            }
            logits = expanded.prune(decoder, level, cancel)?;
            self = expanded;
        }
        Ok(self)
    }
}
