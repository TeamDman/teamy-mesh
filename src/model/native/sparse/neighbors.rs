use super::super::cuda_pass::CudaPass;
use super::access::Access;
use super::grid::Grid;
use super::grid_index::GridIndex;
use super::layers::PAGE;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// Submanifold 3x3x3 convolution in (x, y, z, channel) kernel order.
/// The neighbor table is reused by every convolution on the same grid.
#[derive(Debug)]
pub(super) struct Neighbors(Tensor);

impl Neighbors {
    fn tile(chunk: &[[u16; 3]], lookup: &GridIndex, cancel: &CancellationScope) -> Result<Tensor> {
        let mut table = vec![-1_i32; chunk.len() * 27];
        for (row, &point) in chunk.iter().enumerate() {
            if row % 512 == 0 {
                cancel.bail_if_cancelled()?;
            }
            let [x, y, z] = point.map(|axis| axis.wrapping_sub(1));
            for dx in 0..3 {
                for dy in 0..3 {
                    for dz in 0..3 {
                        // u16::MAX is never a coordinate. A missing neighbor stays -1.
                        let coord = [x.wrapping_add(dx), y.wrapping_add(dy), z.wrapping_add(dz)];
                        if let Some(&index) = lookup.get(coord) {
                            table[row * 27 + usize::from(dx * 9 + dy * 3 + dz)] = index;
                        }
                    }
                }
            }
        }
        Ok(Tensor::f_from_slice(&table)?.f_reshape([-1, 27])?)
    }

    fn gather(features: &Tensor, table: &Tensor) -> Result<Tensor> {
        let (n, neighbors) = table.size2()?;
        ensure!(neighbors == 27, "Expected a 3×3×3 neighborhood");
        let picks = table.f_reshape([-1])?.f_to_device(features.device())?;
        let missing = picks.f_lt(0)?.f_unsqueeze(1)?;
        let mut gathered = features.f_index_select(0, &picks.f_clamp_min(0)?)?;
        let _ = gathered.f_masked_fill_(&missing, 0.0)?;
        Ok(gathered.f_reshape([n, -1])?)
    }

    // The last grid is visited exactly once. Stream its neighborhoods and
    // consume each convolution tile before advancing. Earlier layers reuse
    // the full table over many residual blocks and still benefit from caching.
    pub(super) fn stream(
        grid: &Grid,
        features: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        access: &Access<'_>,
        cancel: &CancellationScope,
        mut emit: impl FnMut(i64, Tensor) -> Result<()>,
    ) -> Result<()> {
        let (rows, channels) = features.size2()?;
        let (out, x, y, z, input) = weight.size5()?;
        ensure!(
            rows == i64::try_from(grid.xyz.len())?
                && rows > 0
                && channels > 0
                && (x, y, z, input) == (3, 3, 3, channels)
                && bias.size1()? == out,
            "Invalid final sparse convolution"
        );
        let kind = features.f_kind()?;
        let filter = weight
            .f_reshape([out, 27 * channels])?
            .f_to_kind(kind)?
            .f_transpose(0, 1)?;
        let bias = bias.f_to_kind(kind)?;
        let lookup = grid.index(cancel)?;
        let mut start = 0;
        let source = access.source(features, cancel)?;
        let page = if features.device() == weight.device() {
            4096
        } else {
            PAGE
        };
        let page = access.gather_rows(channels, page)?;
        for chunk in grid.xyz.chunks(usize::try_from(page)?) {
            CudaPass::tile(access.gpu, start / page, cancel)?;
            let table = Self::tile(chunk, &lookup, cancel)?;
            let gathered = Self::gather(&source, &table)?;
            cancel.bail_if_cancelled()?;
            let result = gathered
                .f_to_device(weight.device())?
                .f_matmul(&filter)?
                .f_add(&bias)?;
            emit(start, result)?;
            start += i64::try_from(chunk.len())?;
        }
        Ok(())
    }

    pub(super) fn new(grid: &Grid, cancel: &CancellationScope) -> Result<Self> {
        let lookup = grid.index(cancel)?;
        let output = Tensor::f_zeros(
            [i64::try_from(grid.xyz.len())?, 27],
            (Kind::Int, Device::Cpu),
        )?;
        for (batch, chunk) in grid.xyz.chunks(4096).enumerate() {
            let part = Self::tile(chunk, &lookup, cancel)?;
            output
                .f_narrow(0, i64::try_from(batch * 4096)?, part.size2()?.0)?
                .f_copy_(&part)?;
        }
        Ok(Self(output))
    }
    pub(super) fn conv(
        &self,
        features: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        access: &Access<'_>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        self.project(features, weight, bias, None, access, cancel)
    }

    /// Apply the subdivision gather inside each parent tile. Avoid materializing
    /// eight full child feature vectors for every parent in the grid.
    pub(super) fn project(
        &self,
        features: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        children: Option<&[i32]>,
        access: &Access<'_>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        let (rows, channels) = features.size2()?;
        let (out, x, y, z, input) = weight.size5()?;
        ensure!(
            rows > 0
                && channels > 0
                && out > 0
                && (x, y, z, input) == (3, 3, 3, channels)
                && bias.size1()? == out
                && self.0.size2()? == (rows, 27),
            "Unexpected sparse convolution dimensions"
        );
        let kind = features.f_kind()?;
        let transposed = weight
            .f_reshape([out, 27 * channels])?
            .f_to_kind(kind)?
            .f_transpose(0, 1)?;
        let bias = bias.f_to_kind(kind)?;
        let dims = if let Some(ids) = children {
            ensure!(
                out >= 8
                    && out % 8 == 0
                    && !ids.is_empty()
                    && ids.windows(2).all(|p| p[0] < p[1])
                    && ids[0] >= 0
                    && i64::from(ids[ids.len() - 1]) < rows * 8,
                "Invalid child projection"
            );
            [i64::try_from(ids.len())?, out / 8]
        } else {
            [rows, out]
        };
        let output = Tensor::f_zeros(dims, (kind, features.device()))?;
        let mut cursor = 0_usize;
        // Normally 512 rows for the widest 1024→4096 projection. The temporary
        // matrix and time between cancellation checks stay bounded at each level.
        let source = access.source(features, cancel)?;
        let page = if features.device() == weight.device() {
            4096
        } else {
            PAGE
        };
        let chunk = access.gather_rows(channels, (524_288 / channels).clamp(1, page))?;
        let mut offset = 0;
        while offset < rows {
            CudaPass::tile(access.gpu, offset / chunk, cancel)?;
            let n = (rows - offset).min(chunk);
            let table = self.0.f_narrow(0, offset, n)?;
            let gathered = Self::gather(&source, &table)?;
            cancel.bail_if_cancelled()?;
            let result = gathered
                .f_to_device(weight.device())?
                .f_matmul(&transposed)?
                .f_add(&bias)?;
            if let Some(ids) = children {
                let end = ids.partition_point(|&id| i64::from(id) < (offset + n) * 8);
                if end > cursor {
                    let active = Tensor::f_from_slice(&ids[cursor..end])?
                        .f_sub_scalar(offset * 8)?
                        .f_to_device(result.device())?;
                    let selected = result
                        .f_reshape([-1, out / 8])?
                        .f_index_select(0, &active)?;
                    output
                        .f_narrow(0, i64::try_from(cursor)?, i64::try_from(end - cursor)?)?
                        .f_copy_(&selected)?;
                }
                cursor = end;
            } else {
                output.f_narrow(0, offset, n)?.f_copy_(&result)?;
            }
            offset += n;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn covers_boundaries_and_missing_interior_points_against_dense_conv3d() -> Result<()> {
        tch::set_num_threads(1);
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let grid = Grid {
                side: 3,
                xyz: vec![
                    [1, 1, 1],
                    [0, 0, 0],
                    [2, 1, 0],
                    [2, 2, 2],
                    [1, 0, 1],
                    [0, 2, 2],
                ],
            };
            let opts = (Kind::Float, Device::Cpu);
            let kernel = Tensor::f_arange(3 * 27 * 2, opts)?
                .f_sin()?
                .f_reshape([3, 3, 3, 3, 2])?;
            let bias = Tensor::f_from_slice(&[3_f32, -2., 0.125])?;
            let features = Tensor::f_arange(12, opts)?.f_cos()?.f_reshape([6, 2])?;
            let sparse = Neighbors::new(&grid, &scope)?.conv(
                &features,
                &kernel,
                &bias,
                &Access::default(),
                &scope,
            )?;
            let rows = Tensor::f_from_slice(&[13_i64, 0, 21, 26, 10, 8])?;
            let input = Tensor::f_zeros([27, 2], opts)?
                .f_index_copy(0, &rows, &features)?
                .f_reshape([1, 3, 3, 3, 2])?
                .f_permute([0, 4, 1, 2, 3])?;
            let reference = input
                .f_conv3d(
                    &kernel.f_permute([0, 4, 1, 2, 3])?,
                    Some(&bias),
                    [1; 3],
                    [1; 3],
                    [1; 3],
                    1,
                )?
                .f_permute([0, 2, 3, 4, 1])?
                .f_reshape([27, 3])?
                .f_index_select(0, &rows)?;
            assert!(sparse.f_allclose(&reference, 1e-5, 1e-6, false)?);
            Ok(())
        })
    }
    #[test]
    fn streamed_final_layer_preserves_neighbors_across_tile_boundary() -> Result<()> {
        tch::set_num_threads(1);
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let grid = Grid {
                side: 32,
                xyz: (0_u16..4311)
                    .map(|i| [i / 1024, (i / 32) % 32, i % 32])
                    .collect(),
            };
            let opts = (Kind::Float, Device::Cpu);
            let kernel = Tensor::f_arange(3 * 27 * 2, opts)?
                .f_sin()?
                .f_reshape([3, 3, 3, 3, 2])?;
            let features = Tensor::f_arange(4311 * 2, opts)?
                .f_cos()?
                .f_reshape([4311, 2])?;
            let bias = Tensor::f_from_slice(&[3_f32, -2., 0.125])?;
            let expected = Neighbors::new(&grid, &scope)?.conv(
                &features,
                &kernel,
                &bias,
                &Access::default(),
                &scope,
            )?;
            let mut seen = 0;
            Neighbors::stream(
                &grid,
                &features,
                &kernel,
                &bias,
                &Access::default(),
                &scope,
                |start, rows| {
                    assert_eq!(start, seen);
                    let n = rows.size2()?.0;
                    assert!(rows.f_equal(&expected.f_narrow(0, start, n)?)?);
                    seen += n;
                    Ok(())
                },
            )?;
            assert_eq!(seen, 4311);
            Ok(())
        })
    }
    #[test]
    fn tiled_children_preserve_gather_order_and_skip_empty_chunks() -> Result<()> {
        tch::set_num_threads(1);
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let rows = 8200_i64;
            let options = (Kind::Float, Device::Cpu);
            let row_ids = Tensor::f_arange(rows, (Kind::Int, Device::Cpu))?
                .f_reshape([-1, 1])?
                .f_repeat([1, 27])?;
            let neighbors = Neighbors(row_ids);
            let x = Tensor::f_arange(rows, options)?
                .f_sin()?
                .f_reshape([-1, 1])?;
            let w = Tensor::f_arange(16 * 27, options)?
                .f_cos()?
                .f_reshape([16, 3, 3, 3, 1])?;
            let b = Tensor::f_arange(16, options)?;
            let keep = [0_i32, 1, 7, 9, 32766, 65536, 65598];
            let full = neighbors
                .conv(&x, &w, &b, &Access::default(), &scope)?
                .f_reshape([-1, 2])?
                .f_index_select(0, &Tensor::f_from_slice(&keep)?)?;
            let tiled = neighbors.project(&x, &w, &b, Some(&keep), &Access::default(), &scope)?;
            assert!(full.f_equal(&tiled)?);
            let _ = neighbors
                .project(&x, &w, &b, Some(&[8, 7]), &Access::default(), &scope)
                .expect_err("order");
            Ok(())
        })
    }
}
