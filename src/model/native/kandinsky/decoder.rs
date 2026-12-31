use super::super::cuda_pass::CudaPass;
use super::super::warp::Warp;
use super::parameters::Parameters;
use crate::model::kandinsky::Flow;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct Decoder<'a> {
    pub(super) kernel: Warp,
    pub(super) net: Parameters,
    pub(super) pass: &'a CudaPass,
    pub(super) stage: Flow,
}

impl Decoder<'_> {
    pub(super) fn linear(&self, x: &Tensor, root: &str, bias: bool) -> Result<Tensor> {
        self.net.linear(x, &format!("vae.{root}"), bias, Kind::Half)
    }
    pub(super) fn norm(&self, x: &Tensor, key: &str, residual: bool) -> Result<Tensor> {
        let weight = self.net.get(&format!("vae.{key}.scale"))?;
        if residual {
            self.kernel.affine(x, weight, None)
        } else {
            self.kernel.affine(x, &weight.f_add_scalar(1.)?, None)
        }
    }
    pub(super) fn centered(&self, x: &Tensor, key: &str) -> Result<Tensor> {
        let scale = self
            .net
            .get(&format!("vae.{key}.scale"))?
            .f_add_scalar(1.)?;
        let shift = self.net.get(&format!("vae.{key}.shift"))?;
        self.kernel.affine(x, &scale, Some(shift))
    }
    pub(super) fn head(&self, x: &Tensor, key: &str) -> Result<Tensor> {
        let scale = self.net.get(&format!("vae.{key}"))?;
        let (heads, dim) = scale.size2()?;
        ensure!(
            dim == 48 && matches!(heads, 16 | 24),
            "Unexpected VAE attention head dimensions"
        );
        let factor = (20. / 48_f64.sqrt()).sqrt();
        Ok(self
            .kernel
            .rms(&x.f_view([-1, heads, dim])?)?
            .f_mul(&scale.f_add_scalar(factor)?)?)
    }
    pub(super) fn attend(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (count, heads, width) = q.size3()?;
        let prepare = |item: &Tensor| {
            item.f_view([-1, heads, width])?
                .f_transpose(0, 1)?
                .f_unsqueeze(0)
        };
        let query = prepare(q)?;
        let key = prepare(k)?;
        let value = prepare(v)?;
        if mask.is_none() {
            let choice = Tensor::f_internal_fused_sdp_choice::<&Tensor>(
                &query, &key, &value, None, 0., false, None, false,
            )?;
            ensure!(
                matches!(choice, 1..=3),
                "VAE attention requires a bounded kernel"
            );
        } else {
            ensure!(
                count <= 128 && key.size4()?.2 <= 16512,
                "VAE masked attention tile out of range"
            );
        }
        Ok(Tensor::f_scaled_dot_product_attention(
            &query, &key, &value, mask, 0., false, None, false,
        )?
        .f_select(0, 0)?
        .f_transpose(0, 1)?
        .f_reshape([count, -1])?)
    }
    pub(super) fn ffn(&self, x: &Tensor, key: &str) -> Result<Tensor> {
        let gates = self.linear(x, &format!("{key}ffn0"), true)?;
        let half = gates.size2()?.1 / 2;
        let activated = self.kernel.swiglu(
            &gates.f_narrow(1, half, half)?,
            &gates.f_narrow(1, 0, half)?,
        )?;
        self.linear(&activated, &format!("{key}ffn1"), false)
    }
    pub(super) fn cross(&self, root: &str, x: &Tensor, kv: &(Tensor, Tensor)) -> Result<Tensor> {
        let query = self.linear(
            &self.norm(x, &format!("{root}.qnorm"), false)?,
            &format!("{root}.qmap"),
            false,
        )?;
        let normalized = self.head(&query, &format!("{root}.qk_norm.qscale"))?;
        let result = Self::attend(&normalized, &kv.0, &kv.1, None)?;
        let projected = self.linear(&result, &format!("{root}.out"), false)?;
        let x = x.f_add(&self.norm(&projected, &format!("{root}.resnorm"), true)?)?;
        let ffn = self.ffn(
            &self.norm(&x, &format!("{root}.ffn.norm"), false)?,
            &format!("{root}.ffn."),
        )?;
        Ok(x.f_add(&self.norm(&ffn, &format!("{root}.ffn_resnorm"), true)?)?)
    }
    pub(super) fn context(&self, root: &str, features: &Tensor) -> Result<(Tensor, Tensor)> {
        let normalized = self.norm(features, &format!("{root}.kvnorm"), false)?;
        let projected = self.linear(&normalized, &format!("{root}.kvmap"), false)?;
        let half = projected.size2()?.1 / 2;
        Ok((
            self.head(
                &projected.f_narrow(1, 0, half)?,
                &format!("{root}.qk_norm.kscale"),
            )?,
            projected.f_narrow(1, half, half)?,
        ))
    }
    pub(super) fn features(coords: &Tensor) -> Result<Tensor> {
        let powers = Tensor::f_arange(9, (Kind::Double, Device::Cuda(0)))?.f_div_scalar(9.)?;
        let omega = Tensor::f_pow_scalar(512., &powers)?;
        let phase = coords.f_unsqueeze(-1)?.f_mul(&omega)?;
        let signal = Tensor::f_cat(&[phase.f_sin()?, phase.f_cos()?], -1)?
            .f_flatten(1, 2)?
            .f_to_kind(Kind::Float)?;
        Ok(Tensor::f_cat(&[coords, &signal], 1)?)
    }
    fn transform(&self, input: &Tensor, index: u8) -> Result<Tensor> {
        let root = format!("decoder.blocks.{index}");
        let normalized = self.norm(input, &format!("{root}.attn_norm"), false)?;
        let qkv = self.linear(&normalized, &format!("{root}.to_qkv"), false)?;
        let query = self.head(
            &qkv.f_narrow(1, 0, 1152)?,
            &format!("{root}.qk_norm.qscale"),
        )?;
        let key = self.head(
            &qkv.f_narrow(1, 1152, 1152)?,
            &format!("{root}.qk_norm.kscale"),
        )?;
        let attended = Self::attend(&query, &key, &qkv.f_narrow(1, 2304, 1152)?, None)?;
        drop((query, key, qkv));
        let update = self.linear(&attended, &format!("{root}.to_out"), false)?;
        let x = input.f_add(&self.norm(&update, &format!("{root}.attn_resnorm"), true)?)?;
        let hidden = self.norm(&x, &format!("{root}.ffn_norm"), false)?;
        let ffn = self.ffn(&hidden, &format!("{root}."))?;
        Ok(x.f_add(&self.norm(&ffn, &format!("{root}.ffn_resnorm"), true)?)?)
    }
    pub(super) fn decode_features(
        &self,
        latent: &Tensor,
        anchors: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        self.pass.before("Kandinsky3D VAE features", cancel)?;
        let pcd = match self.stage {
            Flow::Coarse => anchors.shallow_clone(),
            Flow::Detail => anchors
                .f_clamp(-1., 1.)?
                .f_div_scalar(2.)?
                .f_add_scalar(0.5)?
                .f_mul_scalar(128.)?
                .f_floor()?
                .f_clamp(0., 127.)?
                .f_add_scalar(0.5)?
                .f_div_scalar(128.)?
                .f_mul_scalar(2.)?
                .f_sub_scalar(1.)?,
        };
        let position = self.linear(&Self::features(&pcd)?, "decoder.input_pos", false)?;
        let mut hidden = self
            .linear(latent, "decoder.input_map", true)?
            .f_add(&position)?;
        for i in 0..16 {
            self.pass.monitor(cancel)?;
            hidden = self.transform(&hidden, i)?;
        }
        self.pass.block(cancel)?;
        Ok(hidden)
    }
}
