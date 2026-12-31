use super::decoder::Decoder;
use super::voxel_level::VoxelLevel;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

impl VoxelLevel {
    // Activate one tile at a time. Row zero is the missing-neighbor
    // sentinel for all 27 taps of a 3 x 3 x 3 submanifold convolution.
    fn activation(
        &self,
        decoder: &Decoder<'_>,
        root: &str,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let (n, width) = self.state.size2()?;
        let out = Tensor::f_zeros([n + 1, width], (Kind::Half, Device::Cuda(0)))?;
        for start in (0..n).step_by(131_072) {
            decoder.pass.monitor(cancel)?;
            let count = (n - start).min(131_072);
            let normalized = decoder.norm(
                &self.state.f_narrow(0, start, count)?,
                &format!("{root}.norm"),
                false,
            )?;
            out.f_narrow(0, start + 1, count)?
                .f_copy_(&normalized.f_silu()?)?;
        }
        Ok(out)
    }

    // Each warp reads one bounded set of patches. The channel varies
    // fastest, followed by z, y, then x, matching the stored ODHW-I layout.
    // The second projection can accumulate directly into the residual.
    fn convolution(
        &mut self,
        decoder: &Decoder<'_>,
        src: &Tensor,
        neighbors: &Tensor,
        root: &str,
        pass: u8,
        cancel: &CancellationScope,
    ) -> Result<Option<Tensor>> {
        let name = format!("vae.{root}.conv{pass}");
        let w = decoder.net.get(&format!("{name}.weight"))?;
        let b = decoder.net.get(&format!("{name}.bias"))?;
        let (n, width) = self.state.size2()?;
        ensure!(
            matches!(width, 96 | 192 | 384)
                && w.kind() == Kind::Half
                && b.kind() == Kind::Half
                && src.kind() == Kind::Half
                && neighbors.kind() == Kind::Int
                && (1..=12_000_000).contains(&n)
                && w.size() == [width, 3, 3, 3, width]
                && b.size1()? == width
                && neighbors.size2()? == (n, 27)
                && src.size2()? == (n + 1, width),
            "Invalid sparse convolution shape"
        );
        let out = if pass == 1 {
            Some(Tensor::f_zeros(
                [n + 1, width],
                (Kind::Half, Device::Cuda(0)),
            )?)
        } else {
            None
        };
        let tile = 65_536;
        for start in (0..n).step_by(tile) {
            decoder.pass.monitor(cancel)?;
            let count = (n - start).min(i64::try_from(tile)?);
            let indices = neighbors.f_narrow(0, start, count)?;
            let hidden = Tensor::f_empty([count, width], (Kind::Half, Device::Cuda(0)))?;
            // SAFETY: each tile owns count rows of 27 neighbor IDs and
            // count * width outputs. Width is a multiple of 32. The
            // driver checks the launch and the device checks input IDs.
            unsafe {
                decoder
                    .kernel
                    .field_call(12, [width, count, n, 0], &[src, &indices, w, b, &hidden])
            }?;
            if let Some(dest) = &out {
                dest.f_narrow(0, start + 1, count)?
                    .f_copy_(&hidden.f_silu()?)?;
                if start % (i64::try_from(tile)? * 16) == 0 {
                    decoder.pass.block(cancel)?;
                }
            } else {
                let update = decoder.norm(&hidden, &format!("{root}.resnorm"), true)?;
                let _ = self.state.f_narrow(0, start, count)?.f_add_(&update)?;
            }
        }
        Ok(out)
    }

    pub(super) fn residual(
        &mut self,
        decoder: &Decoder<'_>,
        neighbors: &Tensor,
        root: &str,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let input = self.activation(decoder, root, cancel)?;
        let hidden = self
            .convolution(decoder, &input, neighbors, root, 1, cancel)?
            .ok_or_else(|| eyre::eyre!("Missing first convolution"))?;
        drop(input);
        self.convolution(decoder, &hidden, neighbors, root, 2, cancel)?;
        Ok(())
    }
}
