use super::super::warp::Warp;
use crate::model::kandinsky::Flow;
use eyre::Result;
use eyre::ensure;
use std::ffi::c_void;
use tch::Device;
use tch::Kind;
use tch::Tensor;

unsafe extern "C" {
    fn mesh_geometry_rotate_run(
        owner: *mut c_void,
        input: *const c_void,
        cosines: *const c_void,
        sines: *const c_void,
        output: *mut c_void,
        tokens: i32,
        axes: i32,
        pairs: i32,
    ) -> i32;
}

pub(super) struct Rotation {
    cos: Tensor,
    sin: Tensor,
}
impl Rotation {
    pub(super) fn new(coords: &Tensor, stage: Flow) -> Result<Self> {
        let (res, pairs) = match stage {
            Flow::Coarse => (32_f32, 16),
            Flow::Detail => (128_f32, 24),
        };
        Self::prepare(coords, res, pairs)
    }
    pub(super) fn voxel(coords: &Tensor, stage: Flow) -> Result<Self> {
        Self::prepare(coords, if stage == Flow::Coarse { 64. } else { 128. }, 8)
    }
    fn prepare(coords: &Tensor, res: f32, pairs: i64) -> Result<Self> {
        let device = Device::Cuda(0);
        let (tokens, axes) = coords.size2()?;
        ensure!(
            coords.device() == device
                && coords.kind() == Kind::Float
                && (1..=if pairs == 8 { 262_144 } else { 32_768 }).contains(&tokens)
                && matches!(axes, 2 | 3),
            "Invalid coordinates"
        );
        let powers = Tensor::f_arange(pairs, (Kind::Double, device))?.f_div_scalar(pairs)?;
        let frequency = Tensor::f_from_slice(&[2. * res])?
            .f_to_device(device)?
            .f_to_kind(Kind::Double)?
            .f_log()?
            .f_neg()?
            .f_mul(&powers)?
            .f_exp()?;
        let angle = coords
            .f_mul_scalar(f64::from(res) * 0.5)?
            .f_to_kind(Kind::Double)?
            .f_unsqueeze(-1)?
            .f_mul(&frequency)?;
        Ok(Self {
            cos: angle.f_cos()?.f_contiguous()?,
            sin: angle.f_sin()?.f_contiguous()?,
        })
    }
    pub(super) fn apply(&self, kernel: &Warp, input: &Tensor) -> Result<Tensor> {
        let (length, axes, pairs) = self.cos.size3()?;
        let (tokens, heads, width) = input.size3()?;
        ensure!(
            tokens > 0
                && tokens <= length
                && heads == if pairs == 8 { 16 } else { 12 }
                && width == 2 * axes * pairs
                && input.kind() == Kind::Half
                && input.is_contiguous()
                && input.device() == Device::Cuda(0),
            "Invalid rotary tensor"
        );
        let output = Tensor::f_empty_like(input)?;
        let handle = kernel.geometry_handle()?;
        // SAFETY: both private contiguous double tables have at least
        // tokens * axes * pairs elements. The kernel checks bounds and
        // synchronizes the current stream before any tensor may drop.
        let result = unsafe {
            mesh_geometry_rotate_run(
                handle.as_ptr(),
                input.data_ptr(),
                self.cos.data_ptr(),
                self.sin.data_ptr(),
                output.data_ptr(),
                i32::try_from(tokens)?,
                i32::try_from(axes)?,
                i32::try_from(pairs)?,
            )
        };
        ensure!(
            result == 0,
            "Geometry rotation returned CUDA status {result}"
        );
        Ok(output)
    }
}
