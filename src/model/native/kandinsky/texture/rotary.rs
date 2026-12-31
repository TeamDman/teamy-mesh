use super::super::trace::Trace;
use super::GPU;
use super::LOW;
use eyre::Result;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// Image conditioning occupies the first 1024 image tokens. The rotary
/// grid includes one additional conditioning tile which is skipped.
pub(super) struct Rotary {
    cos: Tensor,
    sin: Tensor,
}
impl Rotary {
    pub(super) fn new(trace: &mut Trace<'_>, cancel: &CancellationScope) -> Result<Self> {
        let options = (Kind::Float, Device::Cpu);
        let exponents = Tensor::f_arange(32, options)?.f_div_scalar(32.)?;
        let inverse = Tensor::f_pow_scalar(10_000., &exponents)?.f_reciprocal()?;
        let coord = |size: i64| -> Result<Tensor> {
            Ok(Tensor::f_arange(size, options)?
                .f_mul_scalar(256_i64 / size)?
                .f_outer(&inverse)?)
        };
        let height = coord(128_i64)?
            .f_unsqueeze(1)?
            .f_expand([128, 64, 32], false)?;
        let width = coord(64)?.f_unsqueeze(0)?.f_expand([128, 64, 32], false)?;
        let axis = Tensor::f_cat(&[height, width], -1)?;
        let grid = Tensor::f_cat(&[&axis, &axis], -1)?.f_reshape([8192, 128])?;
        let mut pack = |name: &str, values: Tensor| -> Result<Tensor> {
            let rows = Tensor::f_cat(
                &[
                    values.f_narrow(0, 0, 1024)?,
                    values.f_narrow(0, 2048, 6144)?,
                ],
                0,
            )?;
            trace.record(name, &rows, false, cancel)?;
            Ok(rows.f_to_device(GPU)?)
        };
        Ok(Self {
            cos: pack("rotary_cos", grid.f_cos()?)?,
            sin: pack("rotary_sin", grid.f_sin()?)?,
        })
    }
    pub(super) fn apply(&self, heads: &Tensor) -> Result<()> {
        let mut image = heads.f_narrow(2, 16, 7168)?;
        let first = image.f_narrow(3, 0, 64)?;
        let last = image.f_narrow(3, 64, 64)?;
        let rotated = Tensor::f_cat(&[last.f_neg()?, first], 3)?;
        let real = image.f_to_kind(Kind::Float)?.f_mul(&self.cos)?;
        let combined = real.f_add(&rotated.f_to_kind(Kind::Float)?.f_mul(&self.sin)?)?;
        image.f_copy_(&combined.f_to_kind(LOW)?)?;
        Ok(())
    }
}
