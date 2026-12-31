//! `CogView4` texture `AutoencoderKL`. BF16 convolutions and posterior sampling,
//! float32 group normalization under the checkpoint's CUDA autocast policy.
use super::super::super::cuda_pass::CudaPass;
use super::super::parameters::Parameters;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const LOW: Kind = Kind::BFloat16;

pub(super) struct Vae<'a> {
    pub(super) weights: Parameters,
    pub(super) pass: &'a CudaPass,
    pub(super) cancel: &'a CancellationScope,
}

impl Vae<'_> {
    fn convolution(&self, name: &str, input: &Tensor, stride: i64, padding: i64) -> Result<Tensor> {
        self.pass.monitor(self.cancel)?;
        let filters = self.weights.get(&format!("{name}.weight"))?;
        let bias = self.weights.get(&format!("{name}.bias"))?;
        let y = input.f_to_kind(LOW)?.f_conv2d(
            filters,
            Some(bias),
            [stride; 2],
            [padding; 2],
            [1, 1],
            1,
        )?;
        Ok(y)
    }

    fn activation(&self, name: &str, input: &Tensor) -> Result<Tensor> {
        self.pass.monitor(self.cancel)?;
        let weight = self
            .weights
            .get(&format!("{name}.weight"))?
            .f_to_kind(Kind::Float)?;
        let bias = self
            .weights
            .get(&format!("{name}.bias"))?
            .f_to_kind(Kind::Float)?;
        let mut y = input.f_to_kind(Kind::Float)?.f_group_norm(
            32,
            Some(&weight),
            Some(&bias),
            1e-6,
            true,
        )?;
        Ok(y.f_silu_()?.f_to_kind(LOW)?)
    }

    fn residual(&self, name: &str, x: Tensor) -> Result<Tensor> {
        let first = self.activation(&format!("{name}.norm1"), &x)?;
        let y = self.convolution(&format!("{name}.conv1"), &first, 1, 1)?;
        drop(first);
        let active = self.activation(&format!("{name}.norm2"), &y)?;
        drop(y);
        let y = self.convolution(&format!("{name}.conv2"), &active, 1, 1)?;
        drop(active);
        let skip = if x.size4()?.1 == y.size4()?.1 {
            x
        } else {
            self.convolution(&format!("{name}.conv_shortcut"), &x.f_contiguous()?, 1, 0)?
        };
        let result = skip.f_add(&y)?;
        self.pass.block(self.cancel)?;
        Ok(result)
    }

    fn middle(&self, prefix: &str, x: Tensor) -> Result<Tensor> {
        let x = self.residual(&format!("{prefix}.mid_block.resnets.0"), x)?;
        self.residual(&format!("{prefix}.mid_block.resnets.1"), x)
    }

    fn output(&self, prefix: &str, x: Tensor) -> Result<Tensor> {
        let active = self.activation(&format!("{prefix}.conv_norm_out"), &x)?;
        drop(x);
        self.convolution(&format!("{prefix}.conv_out"), &active, 1, 1)
    }

    pub(super) fn encode(&self, input: &Tensor) -> Result<Tensor> {
        let mut state = self.convolution("encoder.conv_in", input, 1, 1)?;
        for block in 0..4 {
            let name = format!("encoder.down_blocks.{block}");
            for layer in 0..3 {
                state = self.residual(&format!("{name}.resnets.{layer}"), state)?;
            }
            if block < 3 {
                let padded = state.f_constant_pad_nd([0, 1, 0, 1])?;
                drop(state);
                state = self.convolution(&format!("{name}.downsamplers.0.conv"), &padded, 2, 0)?;
            }
        }
        let moments = self.output("encoder", self.middle("encoder", state)?)?;
        ensure!(
            moments.kind() == LOW && moments.size4()?.1 == 32,
            "Unexpected CogView posterior"
        );
        let mean = moments.f_narrow(1, 0, 16)?;
        let std = moments
            .f_narrow(1, 16, 16)?
            .f_clamp(-30., 20.)?
            .f_mul_scalar(0.5)?
            // CUDA autocast promotes exp to float32. The posterior noise
            // is still drawn from the BF16 moments' original dtype.
            .f_to_kind(Kind::Float)?
            .f_exp()?;
        let noise = Tensor::f_randn(mean.size().as_slice(), (LOW, Device::Cuda(0)))?;
        Ok(mean.f_add(&std.f_mul(&noise)?)?)
    }

    pub(super) fn decode(&self, latent: &Tensor) -> Result<Tensor> {
        let mut state = self.middle(
            "decoder",
            self.convolution("decoder.conv_in", latent, 1, 1)?,
        )?;
        for block in 0..4 {
            let name = format!("decoder.up_blocks.{block}");
            for layer in 0..4 {
                state = self.residual(&format!("{name}.resnets.{layer}"), state)?;
            }
            if block < 3 {
                let (_, _, h, w) = state.size4()?;
                let scaled = state.f_upsample_nearest2d([h * 2, w * 2], None, None)?;
                drop(state);
                state = self.convolution(&format!("{name}.upsamplers.0.conv"), &scaled, 1, 1)?;
                drop(scaled);
                if block == 2 {
                    self.pass.trim(self.cancel)?;
                }
            }
        }
        let decoded = self.output("decoder", state)?.f_to_kind(Kind::Float)?;
        Ok(decoded
            .f_clamp(-1., 1.)?
            .f_add_scalar(1.)?
            .f_mul_scalar(0.5)?)
    }
}
