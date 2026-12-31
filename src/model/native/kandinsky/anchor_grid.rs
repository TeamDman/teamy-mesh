use super::super::cuda_pass::CudaPass;
use super::super::warp::Warp;
use super::surface::Surface;
use crate::model::kandinsky::farthest_indices;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const POINTS: i64 = 1 << 20;
const COUNT: i64 = 32_768;
const CUDA: Device = Device::Cuda(0);
const FLOAT: (Kind, Device) = (Kind::Float, CUDA);

fn areas(a: &Tensor, b: &Tensor, c: &Tensor) -> Result<Tensor> {
    let normals = b.f_sub(a)?.f_cross(&c.f_sub(a)?, -1)?;
    Ok(normals
        .f_norm_scalaropt_dim(2., [-1], false)?
        .f_mul_scalar(0.5)?)
}

impl Surface {
    // Integrate areas and first moments in double precision. Cast the
    // centroid and infinity radius before applying the training margin.
    pub(super) fn normalize(
        &self,
        pass: &CudaPass,
        cancel: &CancellationScope,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let vertices = self.vertices.f_to_kind(Kind::Double)?;
        let origin = vertices.f_mean_dim(&[0_i64][..], false, Kind::Double)?;
        let mut area = Tensor::f_zeros([], (Kind::Double, CUDA))?;
        let mut moment = Tensor::f_zeros([3], (Kind::Double, CUDA))?;
        let n = self.faces.size2()?.0;
        for begin in (0..n).step_by(1 << 20) {
            pass.monitor(cancel)?;
            let m = (n - begin).min(POINTS);
            let ids = self
                .faces
                .f_narrow(0, begin, m)?
                .f_to_kind(Kind::Int64)?
                .f_view([-1])?;
            let tri = vertices
                .f_index_select(0, &ids)?
                .f_view([m, 3, 3])?
                .f_sub(&origin)?;
            let weights = areas(
                &tri.f_select(1, 0)?,
                &tri.f_select(1, 1)?,
                &tri.f_select(1, 2)?,
            )?;
            area = area.f_add(&weights.f_sum(Kind::Double)?)?;
            let centers = tri.f_sum_dim_intlist(&[1_i64][..], false, Kind::Double)?;
            let weighted = weights.f_unsqueeze(1)?.f_mul(&centers)?.f_div_scalar(3.)?;
            moment =
                moment.f_add(&weighted.f_sum_dim_intlist(&[0_i64][..], false, Kind::Double)?)?;
        }
        let shift = moment.f_div(&area)?.f_add(&origin)?;
        let radius = vertices
            .f_sub(&shift)?
            .f_abs()?
            .f_max()?
            .f_to_kind(Kind::Float)?;
        let r = radius.f_double_value(&[])?;
        ensure!(r.is_finite() && r > 0., "Empty or nonfinite surface");
        let shift = shift.f_to_kind(Kind::Float)?;
        let normalized = self
            .vertices
            .f_sub(&shift)?
            .f_div(&radius)?
            .f_mul_scalar(1. - 2. * 3_f64.sqrt() / 256.)?
            .f_mul_scalar(1. - 1.0e-6)?;
        Ok((normalized, shift, radius.f_reciprocal()?.f_view([1])?))
    }
    fn random_points(&self, positions: &Tensor) -> Result<Tensor> {
        let corner = |i| positions.f_index_select(0, &self.faces.f_select(1, i)?);
        let (first, second, third) = (corner(0)?, corner(1)?, corner(2)?);
        let cdf = areas(&first, &second, &third)?.f_cumsum(0, Kind::Float)?;
        let cdf = cdf.f_div(&cdf.f_select(0, -1)?)?;
        let samples = Tensor::f_rand([POINTS], FLOAT)?;
        let ids = samples
            .f_searchsorted(&cdf, false, false, "left", None::<&Tensor>)?
            .f_clamp_max(self.faces.size2()?.0 - 1)?;
        let u = Tensor::f_rand([POINTS], FLOAT)?.f_sqrt()?.f_unsqueeze(1)?;
        let v = Tensor::f_rand([POINTS], FLOAT)?.f_unsqueeze(1)?;
        let left = u
            .f_rsub_scalar(1.)?
            .f_mul(&first.f_index_select(0, &ids)?)?;
        let middle = u
            .f_mul(&v.f_rsub_scalar(1.)?)?
            .f_mul(&second.f_index_select(0, &ids)?)?;
        let right = u.f_mul(&v)?.f_mul(&third.f_index_select(0, &ids)?)?;
        Ok(left.f_add(&middle)?.f_add(&right)?)
    }
    pub(super) fn voxelize(
        &self,
        normalized: &Tensor,
        kernel: &Warp,
        pass: &CudaPass,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let mask = Tensor::f_zeros([128, 128, 128], (Kind::Int, CUDA))?;
        let status = Tensor::f_zeros([1], (Kind::Int, CUDA))?;
        let unit = |p: &Tensor| p.f_div_scalar(2.)?.f_add_scalar(0.5)?.f_clamp(0., 1.);
        let positions = unit(normalized)?;
        let n = self.faces.size2()?.0;
        for start in (0..n).step_by(65536) {
            pass.monitor(cancel)?;
            let m = (n - start).min(65536);
            let idx = self.faces.f_narrow(0, start, m)?.f_view([-1])?;
            let tri = positions.f_index_select(0, &idx)?;
            ensure!(
                tri.kind() == Kind::Float && tri.size2()? == (m * 3, 3),
                "Invalid triangle tile"
            );
            // SAFETY: m contiguous float3 triplets, one signed error
            // counter and one int per voxel. Coordinates are clamped.
            unsafe { kernel.field_call(10, [128, m, 1, 0], &[&tri, &mask, &status]) }?;
            ensure!(
                status.f_int64_value(&[0])? == 0,
                "Oversized coarse triangle"
            );
        }
        let samples = unit(&self.random_points(normalized)?)?;
        ensure!(
            samples.kind() == Kind::Float && samples.size2()? == (POINTS, 3),
            "Invalid surface samples"
        );
        // SAFETY: all POINTS float3 samples lie in the unit cube.
        // Destination is the same dense 128 cubed mask as above.
        unsafe { kernel.field_call(11, [128, POINTS, 1, 0], &[&samples, &mask]) }?;
        Ok(mask)
    }
}

pub(super) fn sample_indices(
    mut mask: Tensor,
    pass: &CudaPass,
    cancel: &CancellationScope,
) -> Result<(Tensor, i64)> {
    let n = mask.f_count_nonzero(None)?.f_int64_value(&[])?;
    ensure!(n > 0, "Empty voxelization");
    if n >= COUNT {
        let cells = mask.f_nonzero()?.f_to_kind(Kind::Int)?.f_contiguous()?;
        let mut cpu = vec![[0_i32; 3]; usize::try_from(n)?];
        cells
            .f_to_device(Device::Cpu)?
            .f_copy_data(cpu.as_flattened_mut(), cells.numel())?;
        let ids = farthest_indices(&cpu, usize::try_from(COUNT)?, cancel)?
            .into_iter()
            .map(i64::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        return Ok((
            cells.f_index_select(0, &Tensor::f_from_slice(&ids)?.f_to_device(CUDA)?)?,
            n,
        ));
    }
    let mut remaining = COUNT - n;
    while remaining > 0 {
        pass.monitor(cancel)?;
        let dilated = mask
            .f_to_kind(Kind::Float)?
            .f_unsqueeze(0)?
            .f_max_pool3d([3; 3], [1; 3], [1; 3], [1; 3], false)?
            .f_to_kind(Kind::Int)?
            .f_view([128, 128, 128])?;
        let mut additional = dilated
            .f_sub(&mask)?
            .f_view([-1])?
            .f_nonzero()?
            .f_view([-1])?;
        let count = additional.size1()?;
        ensure!(count > 0, "Voxel dilation made no progress");
        if count > remaining {
            let ids = Tensor::f_randperm(count, (Kind::Int, CUDA))?.f_narrow(0, 0, remaining)?;
            additional = additional.f_index_select(0, &ids)?;
            let _ = mask.f_view([-1])?.f_index_fill_(0, &additional, 1)?;
        } else {
            mask = dilated;
        }
        remaining -= count.min(remaining);
    }
    Ok((mask.f_nonzero()?, n))
}
