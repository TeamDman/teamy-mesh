//! Aligned FP16 geometry or BF16 texture storage. Upload one tensor while the
//! original bytes are hashed. The slab stays private until the entire
//! checksum passes. An error drops the partial slab without inference.
use super::super::cuda_pass::CudaPass;
use crate::model::TensorInfo;
use crate::model::kandinsky::Component;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct Slab<'a> {
    data: Tensor,
    cursor: i64,
    pass: &'a CudaPass,
}
fn slots(n: usize) -> Result<usize> {
    n.div_ceil(256)
        .checked_mul(256)
        .ok_or_else(|| eyre!("Parameter alignment overflow"))
}
impl<'a> Slab<'a> {
    pub(super) fn allocate(
        pass: &'a CudaPass,
        table: &[TensorInfo],
        component: Component,
        stored: Kind,
        defer: &impl Fn(&str) -> bool,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        // Texture shards contain F32 parameters. Match the original CPU
        // conversion to BF16 and account only for rows in this resident prefix.
        let output = match (component, stored) {
            (Component::Geometry, Kind::Half) => Kind::Half,
            (Component::Texture, Kind::Float) => Kind::BFloat16,
            _ => return Err(eyre!("Unsupported parameter storage")),
        };
        let width = stored.elt_size_in_bytes();
        let total =
            table
                .iter()
                .filter(|row| !defer(&row.name))
                .try_fold(0_usize, |count, item| {
                    ensure!(
                        item.length.is_multiple_of(width),
                        "Unaligned checkpoint tensor"
                    );
                    count
                        .checked_add(slots(item.length / width)?)
                        .ok_or_else(|| eyre!("Kandinsky checkpoint overflow"))
                })?;
        ensure!(
            (1..=4_500_000_000_usize).contains(&total),
            "Invalid parameter slab extent"
        );
        pass.before("Kandinsky3D streamed parameter transfer", cancel)?;
        let data = Tensor::f_empty([i64::try_from(total)?], (output, Device::Cuda(0)))?;
        Ok(Self {
            data,
            cursor: 0,
            pass,
        })
    }
    pub(super) fn upload(&mut self, source: &Tensor, cancel: &CancellationScope) -> Result<Tensor> {
        self.pass.monitor(cancel)?;
        ensure!(
            source.kind() == self.data.kind(),
            "Unexpected tensor precision"
        );
        let n = source.numel();
        let mut view = self
            .data
            .f_narrow(0, self.cursor, i64::try_from(n)?)?
            .f_view(source.size().as_slice())?;
        view.f_copy_(source)?;
        self.cursor += i64::try_from(slots(n)?)?;
        Ok(view)
    }
    pub(super) fn verify(self, cancel: &CancellationScope) -> Result<()> {
        ensure!(
            self.cursor == self.data.size1()?,
            "Incomplete parameter slab"
        );
        self.pass.block(cancel)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_view_is_512_byte_aligned() -> Result<()> {
        assert_eq!(slots(1)?, 256);
        assert_eq!(slots(256)?, 256);
        assert_eq!(slots(257)?, 512);
        let _ = slots(usize::MAX).expect_err("reject alignment overflow");
        Ok(())
    }
}
