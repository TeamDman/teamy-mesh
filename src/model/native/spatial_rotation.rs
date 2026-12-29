use crate::model::StructureEvaluation;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;

/// Adjacent pairs rotate in three equal groups. At head width 128, the final pair
/// has zero phase. Both sparse coordinates and dense row-major grids use xyz.
pub(super) struct SpatialRotation {
    coords: Tensor,
    cos: Tensor,
    sin: Tensor,
}

impl SpatialRotation {
    pub(super) fn dense() -> Result<Self> {
        let axis = Tensor::f_arange(16, (Kind::Float, Device::Cpu))?;
        let x = axis.f_repeat_interleave_self_int(256, 0, None)?;
        let y = axis
            .f_repeat_interleave_self_int(16, 0, None)?
            .f_repeat([16])?;
        let z = axis.f_repeat([256])?;
        Self::new(&Tensor::f_stack(&[x, y, z], 1)?, 128)
    }

    pub(super) fn new(coords: &Tensor, width: i64) -> Result<Self> {
        Self::build(coords, width, Device::Cpu, Device::Cpu)
    }

    fn build(
        coords: &Tensor,
        width: i64,
        device: Device,
        frequency_device: Device,
    ) -> Result<Self> {
        let (tokens, columns) = coords.size2()?;
        ensure!(
            tokens > 0 && columns == 3 && width >= 6 && width % 2 == 0,
            "Invalid spatial grid"
        );
        let bands = width / 6;
        let powers =
            Tensor::f_arange(bands, (Kind::Float, frequency_device))?.f_div_scalar(bands)?;
        let frequency = Tensor::f_pow_scalar(10_000.0, &powers)?
            .f_reciprocal()?
            .f_to_device(device)?;
        let phase = coords
            .f_to_device(device)?
            .f_to_kind(Kind::Float)?
            .f_unsqueeze(-1)?
            .f_mul(&frequency)?
            .f_flatten(1, 2)?
            .f_constant_pad_nd([0, width / 2 - bands * 3])?
            .f_reshape([1, tokens, 1, width / 2])?;
        Ok(Self {
            coords: coords.shallow_clone(),
            cos: phase.f_cos()?,
            sin: phase.f_sin()?,
        })
    }

    pub(super) fn move_to_cuda(&mut self, control: Option<StructureEvaluation>) -> Result<()> {
        if let Some(profile) = control.filter(|mode| mode.sparse_phases()) {
            let device = Device::Cuda(0);
            let frequency_device = if profile == StructureEvaluation::WarpFrequency {
                device
            } else {
                Device::Cpu
            };
            *self = Self::build(
                &self.coords,
                self.cos.size4()?.3 * 2,
                device,
                frequency_device,
            )?;
            return Ok(());
        }
        self.cos = self.cos.f_to_device(Device::Cuda(0))?;
        self.sin = self.sin.f_to_device(Device::Cuda(0))?;
        Ok(())
    }
    #[cfg(mesh_cuda_warp)]
    pub(super) fn page(&self, offset: i64, count: i64) -> Result<Self> {
        ensure!((1..=8192).contains(&count), "Invalid rotation page");
        Self::build(
            &self.coords.f_narrow(0, offset, count)?,
            128,
            Device::Cuda(0),
            Device::Cpu,
        )
    }

    pub(super) fn rotate(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, tokens, heads, width) = x.size4()?;
        ensure!(
            self.cos.size4()? == (1, tokens, 1, width / 2) && width % 2 == 0,
            "Mismatched rotary coordinates"
        );
        let pairs = x
            .f_to_kind(Kind::Float)?
            .f_reshape([batch, tokens, heads, width / 2, 2])?;
        let even = pairs.f_select(-1, 0)?;
        let odd = pairs.f_select(-1, 1)?;
        let real = self.cos.f_mul(&even)?.f_addcmul(&self.sin.f_neg()?, &odd)?;
        let imag = self.sin.f_mul(&even)?.f_addcmul(&self.cos, &odd)?;
        Ok(Tensor::f_stack(&[real, imag], -1)?
            .f_reshape([batch, tokens, heads, width])?
            .f_to_kind(x.f_kind()?)?)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ijk_order_and_identity_pad_match_dense_positions() -> Result<()> {
        tch::set_num_threads(1);
        let rope = SpatialRotation::dense()?;
        let q = Tensor::f_from_slice(&[1_f32, 0.0])?.f_repeat([1, 4096, 1, 64])?;
        let v = rope.rotate(&q)?;
        for (token, channel) in [(1, 84), (16, 42), (256, 0)] {
            assert!((v.f_double_value(&[0, token, 0, channel])? - 1.0_f64.cos()).abs() < 1e-6);
            assert!((v.f_double_value(&[0, token, 0, channel + 1])? - 1.0_f64.sin()).abs() < 1e-6);
            assert!((v.f_double_value(&[0, token, 0, 126])? - 1.0).abs() < 1e-8);
            assert!(v.f_double_value(&[0, token, 0, 127])?.abs() < 1e-8);
        }
        let reversed = Tensor::f_from_slice(&[0_i32, 0, 1, 1, 0, 0])?.f_reshape([2, 3])?;
        let sparse = SpatialRotation::new(&reversed, 128)?.rotate(&q.f_narrow(1, 0, 2)?)?;
        assert!(sparse.f_select(1, 0)?.f_equal(&v.f_select(1, 1)?)?);
        assert!(sparse.f_select(1, 1)?.f_equal(&v.f_select(1, 256)?)?);
        Ok(())
    }
}
