use super::completion::Completion;
use super::decoder::Decoder;
use super::field::Field;
use super::lattice::Lattice;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const INT: (Kind, Device) = (Kind::Int, Device::Cuda(0));

pub(super) fn case_rows() -> Result<Vec<i64>> {
    let raw = include_str!("../../../../reference/kandinsky/marching-cases.hex");
    let mut cases = Vec::with_capacity(256);
    for line in raw.lines() {
        let row = u64::from_str_radix(line, 16)?;
        let mut count = 0;
        for i in 0..16 {
            let edge = (row >> (4 * i)) & 15;
            ensure!(edge == 15 || (edge < 12 && i == count), "Invalid edge list");
            count += i32::from(edge != 15);
        }
        ensure!(line.len() == 16 && count % 3 == 0, "Invalid triangle list");
        cases.push(row.cast_signed());
    }
    ensure!(cases.len() == 256, "Incomplete marching cubes table");
    Ok(cases)
}

fn table() -> Result<Tensor> {
    Ok(Tensor::f_from_slice(&case_rows()?)?.f_to_device(Device::Cuda(0))?)
}

pub(super) struct Marching {
    cells: Tensor,
    pub(super) edges: Tensor,
    pub(super) ranks: Tensor,
    pub(super) seeds: Tensor,
    vertices: i64,
    exposed: i64,
}

impl Marching {
    fn build(decoder: &Decoder<'_>, field: &Field, cancel: &CancellationScope) -> Result<Self> {
        let grid = &field.lattice;
        let count = grid.codes.size1()?;
        let n = grid.point_keys.size1()? * (grid.resolution() / grid.side).pow(3);
        ensure!(
            field.sdf.kind() == Kind::Float && field.sdf.size1()? == count,
            "Expected one distance at each corner"
        );
        let edges = Tensor::f_zeros([(count * 3 + 31) / 32], INT)?;
        let cases = Tensor::f_zeros([n], (Kind::Int64, Device::Cuda(0)))?;
        let status = Tensor::f_zeros([3], INT)?;
        let seeds = Tensor::f_zeros([4096], (Kind::Int64, Device::Cuda(0)))?;
        // SAFETY: Lattice::build checked both point arrays. Each subcell
        // maps to one case. Each corner owns three outgoing edge bits.
        unsafe {
            decoder.kernel.field_call(
                6,
                grid.descriptor(n)?,
                &[
                    &grid.point_keys,
                    &grid.corner_bits,
                    &grid.corner_rank,
                    &field.sdf,
                    &edges,
                    &cases,
                    &grid.point_bits,
                    &status,
                    &seeds,
                ],
            )
        }?;
        ensure!(
            status.f_int64_value(&[0])? == 0,
            "Active cube has a missing corner"
        );
        let exposed = status.f_int64_value(&[1])?;
        if grid.side == 1024 && exposed > 0 {
            ensure!(
                exposed <= 4096 && status.f_int64_value(&[2])? == 0,
                "Unsupported boundary intersection"
            );
        }
        decoder.pass.block(cancel)?;
        let selected = cases.f_masked_select(&cases.f_ne(0)?)?;
        drop(cases);
        let n = selected.size1()?;
        ensure!(
            (1..=30_000_000).contains(&n),
            "Unsupported surface with {n} crossing cells"
        );
        let cells = selected.f_sort(0, false)?.0;
        drop(selected);
        let (ranks, vertices) =
            Lattice::ranks(&decoder.kernel, &edges, grid.side, grid.point_keys.size1()?)?;
        ensure!(
            (5..=30_000_000).contains(&vertices),
            "Unsupported surface with {vertices} vertices"
        );
        decoder.pass.block(cancel)?;
        Ok(Self {
            cells,
            edges,
            ranks,
            vertices,
            exposed,
            seeds: seeds.f_narrow(0, 0, exposed.min(4096))?,
        })
    }

    fn positions(&self, decoder: &Decoder<'_>, field: &Field) -> Result<Tensor> {
        let grid = &field.lattice;
        let mut descriptor = grid.descriptor(grid.codes.size1()?)?;
        descriptor[2] = self.vertices;
        let output = Tensor::f_zeros([self.vertices, 3], (Kind::Float, Device::Cuda(0)))?;
        let error = Tensor::f_zeros([1], INT)?;
        // SAFETY: self.edges and self.ranks were built together from this
        // lattice. Vertex capacity is their final inclusive population.
        unsafe {
            decoder.kernel.field_call(
                8,
                descriptor,
                &[
                    &grid.codes,
                    &grid.corner_bits,
                    &grid.corner_rank,
                    &field.sdf,
                    &self.edges,
                    &self.ranks,
                    &output,
                    &error,
                ],
            )
        }?;
        ensure!(
            error.f_int64_value(&[0])? == 0
                && output.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Invalid crossing edge"
        );
        Ok(output)
    }

    fn faces(&self, decoder: &Decoder<'_>, grid: &Lattice) -> Result<Tensor> {
        let n = self.cells.size1()?;
        let cases = table()?;
        let counts = Tensor::f_empty([n], INT)?;
        let mut shape = grid.descriptor(n)?;
        // SAFETY: one 32-bit count per cell and one packed row per
        // possible 8-bit case. The maximum total fits a signed 32-bit index.
        unsafe {
            decoder
                .kernel
                .field_call(7, shape, &[&self.cells, &cases, &counts])
        }?;
        let ends = counts.f_cumsum(0, Kind::Int)?;
        let total = ends.f_int64_value(&[n - 1])?;
        ensure!(
            (4..=60_000_000).contains(&total),
            "Unsupported {total}-triangle surface"
        );
        shape[2] = total;
        let output = Tensor::f_full([total, 3], -1, INT)?;
        let error = Tensor::f_zeros([1], INT)?;
        // SAFETY: the same cells and validated table determine the
        // prefix sum and the faces. Each range is checked on the device.
        unsafe {
            decoder.kernel.field_call(
                9,
                shape,
                &[
                    &self.cells,
                    &grid.corner_bits,
                    &grid.corner_rank,
                    &self.edges,
                    &self.ranks,
                    &ends,
                    &cases,
                    &output,
                    &error,
                ],
            )
        }?;
        ensure!(
            error.f_int64_value(&[0])? == 0
                && output.f_min()?.f_int64_value(&[])? >= 0
                && output.f_max()?.f_int64_value(&[])? < self.vertices,
            "Invalid surface triangle"
        );
        Ok(output)
    }
}

impl Field {
    pub(super) fn extract(
        &self,
        decoder: &Decoder<'_>,
        cancel: &CancellationScope,
    ) -> Result<Surface> {
        decoder.pass.before("Kandinsky3D marching cubes", cancel)?;
        let marching = Marching::build(decoder, self, cancel)?;
        let vertices = marching.positions(decoder, self)?;
        decoder.pass.block(cancel)?;
        let faces = marching.faces(decoder, &self.lattice)?;
        decoder.pass.block(cancel)?;
        let (vertices, faces, repair) = if self.lattice.side == 1024 && marching.exposed > 0 {
            let completion = Completion {
                field: self,
                marching: &marching,
                cancel,
                pass: decoder.pass,
            };
            let (v, f, r) = completion.apply(vertices, faces)?;
            (v, f, Some(r))
        } else {
            (vertices, faces, None)
        };
        Ok(Surface {
            vertices,
            faces,
            crossings: marching.cells.size1()?
                + i64::try_from(repair.as_ref().map_or(0, |r| r.cells))?,
            exposed: marching.exposed,
            repair,
        })
    }
}
