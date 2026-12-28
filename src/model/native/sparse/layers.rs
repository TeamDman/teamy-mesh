use super::super::Weights;
use super::super::cuda_pass::CudaPass;
use super::super::projection::Projection;
use super::grid::Grid;
use super::guide::Guide;
use super::neighbors::Neighbors;
use super::state::State;
use eyre::Result;
use eyre::ensure;
use std::time::Duration;
use std::time::Instant;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct Layers<'a> {
    pub(super) weights: &'a Weights,
    pub(super) cancel: &'a CancellationScope,
    pub(super) pass: Option<&'a CudaPass>,
}

impl Layers<'_> {
    fn convolution(&self, cells: &Neighbors, features: &Tensor, key: &str) -> Result<Tensor> {
        cells.conv(
            features,
            self.weights.get(&format!("{key}.weight"))?,
            self.weights.get(&format!("{key}.bias"))?,
            self.pass,
            self.cancel,
        )
    }
    fn norm(&self, input: &Tensor, key: &str) -> Result<Tensor> {
        let kind = input.f_kind()?;
        let weights = self
            .weights
            .get(&format!("{key}.weight"))?
            .f_to_kind(kind)?;
        let bias = self.weights.get(&format!("{key}.bias"))?.f_to_kind(kind)?;
        Ok(input.f_layer_norm([input.size2()?.1], Some(&weights), Some(&bias), 1e-6, false)?)
    }

    pub(super) fn residual(&self, group: &mut State, key: &str) -> Result<()> {
        self.cancel.bail_if_cancelled()?;
        let output = self.convolution(&group.neighbors, &group.features, &format!("{key}.conv"))?;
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
        let mut offset = 0;
        while offset < rows {
            CudaPass::tile(self.pass, offset / 1024, self.cancel)?;
            let count = (rows - offset).min(1024);
            let mut slice = output.f_narrow(0, offset, count)?;
            let norm = slice.f_layer_norm([width], Some(&gain), Some(&shift), 1e-6, false)?;
            let up = expand.apply(&norm)?.f_silu()?;
            let down = contract.apply(&up)?;
            slice.f_copy_(&down.f_add(&group.features.f_narrow(0, offset, count)?)?)?;
            offset += count;
        }
        group.features = output;
        Ok(())
    }

    pub(super) fn predict(&self, group: &State, key: &str) -> Result<Vec<u8>> {
        let scores = self
            .weights
            .linear(&group.features, &format!("{key}.to_subdiv"), true)?;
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
        let mut norm = self.norm(&group.features, &format!("{key}.norm1"))?;
        let _ = norm.f_silu_()?;
        drop(group.features);
        let selected = group.neighbors.project(
            &norm,
            self.weights.get(&format!("{key}.conv1.weight"))?,
            self.weights.get(&format!("{key}.conv1.bias"))?,
            Some(picks),
            self.pass,
            self.cancel,
        )?;
        drop(norm);
        drop(group.neighbors);
        drop(group.grid);
        let (rows, width) = selected.size2()?;
        let mut start = 0;
        // Normalize complete rows in place. A second full child grid would
        // duplicate almost a GiB for a multi-million-cell 1024 surface.
        while start < rows {
            CudaPass::tile(self.pass, start / 4096, self.cancel)?;
            let n = (rows - start).min(4096);
            let mut tile = selected.f_narrow(0, start, n)?;
            let mut norm = tile.f_layer_norm::<&Tensor>([width], None, None, 1e-6, false)?;
            let _ = norm.f_silu_()?;
            tile.f_copy_(&norm)?;
            start += n;
        }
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
        let result = Tensor::f_zeros([rows, channels], (kind, hidden.device()))?;
        let mut last = Instant::now();
        progress(0)?;
        Neighbors::stream(
            grid,
            &hidden,
            self.weights.get(&format!("{key}.conv2.weight"))?,
            self.weights.get(&format!("{key}.conv2.bias"))?,
            self.pass,
            self.cancel,
            |offset, tile| {
                let n = tile.size2()?.0;
                Self::residual_skip(&tile, &skip.f_narrow(0, offset, n)?)?;
                let norm = tile.f_layer_norm::<&Tensor>([width], None, None, 1e-5, false)?;
                result
                    .f_narrow(0, offset, n)?
                    .f_copy_(&projection.apply(&norm)?)?;
                let done = offset + n;
                if done == rows || last.elapsed() >= Duration::from_millis(400) {
                    if let Some(pass) = self.pass {
                        pass.block(self.cancel)?;
                    }
                    progress(done)?;
                    last = Instant::now();
                }
                Ok(())
            },
        )?;
        Ok(result)
    }
}
