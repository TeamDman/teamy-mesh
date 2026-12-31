use eyre::Result;
use std::f64::consts::TAU;
use tch::Device;
use tch::Kind;
use tch::Tensor;

/// Row and column phases for the `DINOv3` large checkpoint, with the CLS and
/// four register tokens deliberately outside the rotary coordinate system.
pub(super) struct Rope {
    patches: i64,
    cos: Tensor,
    sin: Tensor,
}
impl Rope {
    pub(super) fn new(grid: u32) -> Result<Self> {
        Self::build(grid, Device::Cpu, Device::Cpu)
    }
    pub(super) fn build(grid: u32, device: Device, frequency_device: Device) -> Result<Self> {
        Self::phases(grid, device, Some(frequency_device))
    }
    /// `Kandinsky3D` overrides the upstream DINO rotation. The checkpoint
    /// uses FP32 CPU periods and direct division on the target device.
    pub(super) fn kandinsky(grid: u32, device: Device) -> Result<Self> {
        Self::phases(grid, device, None)
    }
    fn phases(grid: u32, device: Device, inverse_on: Option<Device>) -> Result<Self> {
        let options = (Kind::Float, device);
        let edge = f64::from(grid);
        let positions = Tensor::f_arange_start_step(0.5, edge, 1.0, options)?
            .f_div_scalar(edge)?
            .f_mul_scalar(2.0)?
            .f_sub_scalar(1.0)?;
        let size = i64::from(grid);
        let row = positions.f_unsqueeze(1)?.f_repeat([1, size])?;
        let col = positions.f_unsqueeze(0)?.f_repeat([size, 1])?;
        let centres = Tensor::f_stack(&[row, col], -1)?.f_reshape([size * size, 2, 1])?;
        let powers = Tensor::f_arange_start_step(
            0.0,
            1.0,
            1.0 / 16.0,
            (Kind::Float, inverse_on.unwrap_or(Device::Cpu)),
        )?;
        let periods = Tensor::f_pow_scalar(100.0, &powers)?;
        let scaled = centres.f_mul_scalar(TAU)?;
        let phase = if inverse_on.is_some() {
            scaled.f_mul(&periods.f_reciprocal()?.f_to_device(device)?)?
        } else {
            scaled.f_div(&periods.f_to_device(device)?)?
        };
        let angle = phase.f_flatten(1, 2)?.f_repeat([1, 2])?;
        Ok(Self {
            patches: size * size,
            cos: angle.f_cos()?,
            sin: angle.f_sin()?,
        })
    }
    /// Move the precomputed phases without recalculating them.
    pub(super) fn on_device(self, device: Device) -> Result<Self> {
        Ok(Self {
            cos: self.cos.f_to_device(device)?,
            sin: self.sin.f_to_device(device)?,
            patches: self.patches,
        })
    }
    pub(super) fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let prefix = x.f_narrow(2, 0, 5)?;
        let grid = x.f_narrow(2, 5, self.patches)?;
        let a = grid.f_narrow(3, 0, 32)?;
        let b = grid.f_narrow(3, 32, 32)?;
        let orthogonal = Tensor::f_cat(&[b.f_neg()?, a], 3)?;
        let rotated = grid
            .f_mul(&self.cos)?
            .f_add(&orthogonal.f_mul(&self.sin)?)?;
        Ok(Tensor::f_cat(&[prefix, rotated], 2)?)
    }
}
#[cfg(test)]
mod tests {
    use super::Rope;
    use eyre::Result;
    use std::f32::consts::PI;
    use tch::Tensor;
    #[test]
    fn rotates_each_axis_at_patch_centres_and_preserves_prefix() -> Result<()> {
        let mut data = vec![0.0_f32; 9 * 64];
        for one in data.as_chunks_mut::<64>().0 {
            one[1] = 1.0;
            one[17] = 1.0;
        }
        let y = Rope::new(2)?.apply(&Tensor::f_from_slice(&data)?.f_reshape([1, 1, 9, 64])?)?;
        let mut values = vec![0.0_f32; data.len()];
        y.f_copy_data(&mut values, data.len())?;
        assert_eq!(&values[..320], &data[..320]);
        for (i, patch) in values[320..].as_chunks::<64>().0.iter().enumerate() {
            let expected = PI * 100.0_f32.powf(-1.0 / 16.0);
            for (axis, positive) in [(1, i >= 2), (17, i % 2 == 1)] {
                let angle = if positive { expected } else { -expected };
                assert!((patch[axis] - angle.cos()).abs() < 1e-6);
                assert!((patch[axis + 32] - angle.sin()).abs() < 1e-6);
            }
        }
        Ok(())
    }
}
