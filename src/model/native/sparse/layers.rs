use super::super::Weights;
use super::super::cuda_pass::CudaPass;
use super::super::projection::Projection;
use super::access::Access;
use super::grid::Grid;
use super::guide::Guide;
use super::neighbors::Neighbors;
use super::state::State;
use crate::model::DecoderBatch;
use eyre::Result;
use eyre::ensure;
use std::time::Duration;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) const PAGE: i64 = 2048;

pub(super) struct Layers<'a> {
    pub(super) weights: &'a Weights,
    pub(super) cancel: &'a CancellationScope,
    pub(super) access: &'a Access<'a>,
}

impl Layers<'_> {
    fn device(&self, input: &Tensor) -> Device {
        if self.access.gpu.is_some() {
            Device::Cuda(0)
        } else {
            input.device()
        }
    }

    /// In paged mode, project independently on complete rows then return
    /// them to their host positions before the next sparse operation.
    fn pages(
        &self,
        input: &Tensor,
        mut apply: impl FnMut(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let device = self.device(input);
        if device == input.device() {
            return apply(input);
        }
        let mut output = Vec::new();
        for (index, page) in input.f_split(PAGE, 0)?.into_iter().enumerate() {
            CudaPass::tile(self.access.gpu, i64::try_from(index)?, self.cancel)?;
            let result = apply(&page.f_to_device(device)?)?;
            output.push(result.f_to_device(input.device())?);
        }
        Ok(Tensor::f_cat(&output, 0)?)
    }

    // The observed CUDA implementation applies the small output heads to
    // all rows in one matrix. Reassemble complete rows on the host first.
    fn whole_head(&self, input: &Tensor, projection: &Projection) -> Result<Tensor> {
        let gpu = self
            .access
            .gpu
            .ok_or_else(|| eyre::eyre!("Complete projection requires CUDA"))?;
        ensure!(
            self.access.batch == Some(DecoderBatch::Grid)
                && input.device() == Device::Cpu
                && input.f_kind()? == Kind::BFloat16
                && input.numel() <= 224 << 20,
            "Complete projection exceeds the 448 MiB BF16 input limit"
        );
        gpu.block(self.cancel)?;
        let result = projection.apply(&input.f_to_device(Device::Cuda(0))?)?;
        gpu.block(self.cancel)?;
        Ok(result.f_to_device(Device::Cpu)?)
    }

    pub(super) fn linear(&self, input: &Tensor, key: &str) -> Result<Tensor> {
        let projection = Projection::new(self.weights, key, true, input.f_kind()?)?;
        self.pages(input, |page| projection.apply(page))
    }

    fn convolution(&self, cells: &Neighbors, features: &Tensor, key: &str) -> Result<Tensor> {
        cells.conv(
            features,
            self.weights.get(&format!("{key}.weight"))?,
            self.weights.get(&format!("{key}.bias"))?,
            self.access,
            self.cancel,
        )
    }
    fn norm_silu(&self, input: &Tensor, key: &str) -> Result<Tensor> {
        let kind = input.f_kind()?;
        let weights = self
            .weights
            .get(&format!("{key}.weight"))?
            .f_to_kind(kind)?;
        let bias = self.weights.get(&format!("{key}.bias"))?.f_to_kind(kind)?;
        let width = input.size2()?.1;
        self.pages(input, |page| {
            let mut result =
                page.f_layer_norm([width], Some(&weights), Some(&bias), 1e-6, false)?;
            let _ = result.f_silu_()?;
            Ok(result)
        })
    }

    pub(super) fn residual(&self, group: &mut State, key: &str) -> Result<()> {
        self.cancel.bail_if_cancelled()?;
        let output = self.convolution(&group.neighbors, &group.features, &format!("{key}.conv"))?;
        self.access.record(key, "conv", &output, self.cancel)?;
        let (rows, width) = output.size2()?;
        let kind = output.f_kind()?;
        let expand = Projection::new(self.weights, &format!("{key}.mlp.0"), true, kind)?;
        let contract = Projection::new(self.weights, &format!("{key}.mlp.2"), true, kind)?;
        let gain = self
            .weights
            .get(&format!("{key}.norm.weight"))?
            .f_to_kind(kind)?;
        let shift = self
            .weights
            .get(&format!("{key}.norm.bias"))?
            .f_to_kind(kind)?;
        let batch = self.access.batch;
        let page = batch.map_or(1024, |mode| mode.residual_rows(width));
        let matrix = matches!(batch, Some(DecoderBatch::Matrix | DecoderBatch::Grid));
        ensure!(
            !matrix || rows <= page,
            "Whole residual grid exceeds the 256 MiB BF16 input limit"
        );
        let mut offset = 0;
        while offset < rows {
            CudaPass::tile(self.access.gpu, offset / page, self.cancel)?;
            let count = (rows - offset).min(page);
            let mut slice = output.f_narrow(0, offset, count)?;
            let norm = slice.f_to_device(gain.device())?.f_layer_norm(
                [width],
                Some(&gain),
                Some(&shift),
                1e-6,
                false,
            )?;
            self.access.record(key, "norm", &norm, self.cancel)?;
            let padding = batch.map_or(0, |mode| mode.pad_final(rows, count));
            let mut up = if padding > 0 {
                expand.apply(&norm.f_constant_pad_nd([0, 0, 0, padding])?)?
            } else {
                expand.apply(&norm)?
            };
            drop(norm);
            if self.access.probe.is_some() {
                self.access
                    .record(key, "expand", &up.f_narrow(0, 0, count)?, self.cancel)?;
            }
            if matrix {
                let _ = up.f_silu_()?;
            } else {
                up = up.f_silu()?;
            }
            if self.access.probe.is_some() {
                self.access
                    .record(key, "silu", &up.f_narrow(0, 0, count)?, self.cancel)?;
            }
            self.cancel.bail_if_cancelled()?;
            let down = contract.apply(&up)?;
            drop(up);
            let down = if padding > 0 {
                down.f_narrow(0, 0, count)?
            } else {
                down
            };
            self.access.record(key, "contract", &down, self.cancel)?;
            let residual = group
                .features
                .f_narrow(0, offset, count)?
                .f_to_device(gain.device())?;
            slice.f_copy_(&down.f_add(&residual)?)?;
            offset += count;
        }
        self.access.record(key, "residual", &output, self.cancel)?;
        group.features = output;
        Ok(())
    }

    pub(super) fn predict(&self, group: &State, key: &str) -> Result<Vec<u8>> {
        let head = format!("{key}.to_subdiv");
        let scores = if self.access.batch == Some(DecoderBatch::Grid) {
            let projection = Projection::new(self.weights, &head, true, group.features.f_kind()?)?;
            self.whole_head(&group.features, &projection)?
        } else {
            self.linear(&group.features, &head)?
        };
        Guide::flags(&scores, self.cancel)
    }

    fn children(&self, group: State, key: &str, picks: &[i32]) -> Result<(Tensor, Tensor)> {
        self.cancel.bail_if_cancelled()?;
        let in_width = group.features.size2()?.1;
        ensure!(
            in_width >= 8 && in_width % 8 == 0,
            "Expected eight subcell chunks"
        );
        let index = Tensor::f_from_slice(picks)?.f_to_device(group.features.device())?;
        let skip = group
            .features
            .f_reshape([-1, in_width / 8])?
            .f_index_select(0, &index)?;
        let norm = self.norm_silu(&group.features, &format!("{key}.norm1"))?;
        drop(group.features);
        let selected = group.neighbors.project(
            &norm,
            self.weights.get(&format!("{key}.conv1.weight"))?,
            self.weights.get(&format!("{key}.conv1.bias"))?,
            Some(picks),
            self.access,
            self.cancel,
        )?;
        drop(norm);
        drop(group.neighbors);
        drop(group.grid);
        let (rows, width) = selected.size2()?;
        let mut start = 0;
        // Normalize complete rows in place. A second full child grid would
        // duplicate almost a GiB for a multi-million-cell 1024 surface.
        let device = self.device(&selected);
        let page_rows = if selected.device() == device {
            4096
        } else {
            PAGE
        };
        while start < rows {
            CudaPass::tile(self.access.gpu, start / page_rows, self.cancel)?;
            let n = (rows - start).min(page_rows);
            let mut tile = selected.f_narrow(0, start, n)?;
            let mut norm = tile.f_to_device(device)?.f_layer_norm::<&Tensor>(
                [width],
                None,
                None,
                1e-6,
                false,
            )?;
            let _ = norm.f_silu_()?;
            tile.f_copy_(&norm)?;
            start += n;
        }
        self.access
            .record(key, "selected", &selected, self.cancel)?;
        Ok((selected, skip))
    }
    fn residual_skip(output: &Tensor, skip: &Tensor) -> Result<()> {
        let (rows, width) = output.size2()?;
        let (n, columns) = skip.size2()?;
        ensure!(
            n == rows && columns > 0 && width % columns == 0,
            "Invalid residual repeat factor"
        );
        let mut skip_view = output.f_view([rows, columns, width / columns])?;
        let _ = skip_view.f_add_(&skip.f_unsqueeze(-1)?)?;
        Ok(())
    }

    pub(super) fn expand(
        &self,
        group: State,
        key: &str,
        grid: Grid,
        picks: &[i32],
    ) -> Result<State> {
        let (hidden, skip) = self.children(group, key, picks)?;
        let neighbors = Neighbors::new(&grid, self.cancel)?;
        let output = self.convolution(&neighbors, &hidden, &format!("{key}.conv2"))?;
        drop(hidden);
        Self::residual_skip(&output, &skip)?;
        self.access.record(key, "grid", &output, self.cancel)?;
        Ok(State {
            features: output,
            grid,
            neighbors,
        })
    }

    pub(super) fn finish(
        &self,
        group: State,
        key: &str,
        grid: &Grid,
        picks: &[i32],
        mut progress: impl FnMut(i64) -> Result<()>,
    ) -> Result<Tensor> {
        let (hidden, skip) = self.children(group, key, picks)?;
        let kind = hidden.f_kind()?;
        let (rows, width) = hidden.size2()?;
        let (channels, inputs) = self.weights.get("output_layer.weight")?.size2()?;
        ensure!(
            width == 64 && inputs == width && matches!(channels, 6 | 7),
            "Invalid output projection"
        );
        let projection = Projection::new(self.weights, "output_layer", true, kind)?;
        let whole = self.access.batch == Some(DecoderBatch::Grid);
        ensure!(
            !whole || rows <= DecoderBatch::Grid.row_limit(),
            "Whole output projection exceeds the 448 MiB BF16 input limit"
        );
        let columns = if whole { width } else { channels };
        let result = Tensor::f_zeros([rows, columns], (kind, hidden.device()))?;
        let mut last = Instant::now();
        progress(0)?;
        Neighbors::stream(
            grid,
            &hidden,
            self.weights.get(&format!("{key}.conv2.weight"))?,
            self.weights.get(&format!("{key}.conv2.bias"))?,
            self.access,
            self.cancel,
            |offset, tile| {
                let n = tile.size2()?.0;
                Self::residual_skip(
                    &tile,
                    &skip.f_narrow(0, offset, n)?.f_to_device(tile.device())?,
                )?;
                self.access.record(key, "grid", &tile, self.cancel)?;
                let norm = tile.f_layer_norm::<&Tensor>([width], None, None, 1e-5, false)?;
                self.access.record("", "final_norm", &norm, self.cancel)?;
                let projected = if whole {
                    norm
                } else {
                    projection.apply(&norm)?
                };
                result.f_narrow(0, offset, n)?.f_copy_(&projected)?;
                let done = offset + n;
                if done == rows || last.elapsed() >= Duration::from_millis(400) {
                    if let Some(pass) = self.access.gpu {
                        pass.block(self.cancel)?;
                    }
                    progress(done)?;
                    last = Instant::now();
                }
                Ok(())
            },
        )?;
        drop(hidden);
        drop(skip);
        let result = if whole {
            self.whole_head(&result, &projection)?
        } else {
            result
        };
        self.access.record("", "logits", &result, self.cancel)?;
        Ok(result)
    }
}
