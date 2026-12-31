use super::super::parameters::Parameters;
use super::super::trace::Trace;
use super::GPU;
use super::LOW;
use super::embedding;
use super::rotary::Rotary;
use eyre::Result;
use eyre::ensure;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// A single classifier-free guidance branch. Text and image share
/// self-attention but use separate conditioning coefficients and MLP calls.
pub(super) struct Streams {
    image: Tensor,
    text: Tensor,
}

fn sample(
    trace: &mut Trace<'_>,
    name: &str,
    stream: &Tensor,
    cancel: &CancellationScope,
) -> Result<()> {
    let flat = stream.f_reshape([-1, 4096])?;
    let count = flat.size2()?.0;
    let ids = Tensor::f_from_slice(&[0_i64, count / 2, count - 1])?.f_to_device(GPU)?;
    trace.record(name, &flat.f_index_select(0, &ids)?, false, cancel)
}

fn modulated(
    stream: &Tensor,
    coefficients: &Tensor,
    offset: i64,
    attention: bool,
) -> Result<Tensor> {
    let mut features = embedding::normalize(stream, 4096)?;
    if attention {
        features = features.f_to_kind(LOW)?;
    }
    let scale = coefficients.f_get(offset + 2)?.f_add_scalar(1.)?;
    Ok(features
        .f_mul(&scale)?
        .f_add(&coefficients.f_get(offset)?)?)
}

fn mix(stream: &Tensor, block: &Tensor, parts: &Tensor, index: i64) -> Result<Tensor> {
    Ok(stream.f_add(&block.f_mul(&parts.f_get(index)?)?)?)
}

fn feed(weights: &Parameters, input: &Tensor, parts: &Tensor, offset: i64) -> Result<Tensor> {
    let x = modulated(input, parts, 6 + offset, false)?;
    let expanded = weights.linear(&x, "ff.net.0.proj", true, LOW)?;
    let out = weights.linear(&expanded.f_gelu("tanh")?, "ff.net.2", true, LOW)?;
    mix(input, &out, parts, 10 + offset)
}

impl Streams {
    pub(super) fn new(weights: &Parameters, condition: &Tensor, patches: &Tensor) -> Result<Self> {
        let prompt = Tensor::f_zeros([1, 16, 4096], (Kind::Float, GPU))?;
        Ok(Self {
            image: Tensor::f_cat(&[&embedding::patch(weights, condition)?, patches], 1)?,
            text: weights.linear(&prompt, "patch_embed.text_proj", true, LOW)?,
        })
    }

    pub(super) fn capture(
        &self,
        trace: &mut Trace<'_>,
        layer: Option<usize>,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let (image, text) = layer.map_or_else(
            || ("tokens".into(), "text".into()),
            |i| (format!("block{i}"), format!("block{i}_text")),
        );
        sample(trace, &image, &self.image, cancel)?;
        sample(trace, &text, &self.text, cancel)
    }

    fn attention(&self, weights: &Parameters, parts: &Tensor, rope: &Rotary) -> Result<Tensor> {
        let text = modulated(&self.text, parts, 1, true)?;
        let image = modulated(&self.image, parts, 0, true)?;
        let features = Tensor::f_cat(&[text, image], 1)?;
        let project = |layer: &str| -> Result<Tensor> {
            let heads = weights
                .linear(&features, layer, true, LOW)?
                .f_view([1, 7184, 32, 128])?
                .f_transpose(1, 2)?;
            if layer == "attn1.to_v" {
                return Ok(heads);
            }
            let qk = embedding::normalize(&heads, 128)?.f_to_kind(LOW)?;
            rope.apply(&qk)?;
            Ok(qk)
        };
        let query = project("attn1.to_q")?;
        let key = project("attn1.to_k")?;
        let value = project("attn1.to_v")?;
        let backend = Tensor::f_internal_fused_sdp_choice::<&Tensor>(
            &query, &key, &value, None, 0., false, None, false,
        )?;
        ensure!(
            matches!(backend, 1..=3),
            "Texture attention needs a fused backend"
        );
        let values = Tensor::f_scaled_dot_product_attention::<&Tensor>(
            &query, &key, &value, None, 0., false, None, false,
        )?;
        weights.linear(
            &values.f_transpose(1, 2)?.f_reshape([1, 7184, 4096])?,
            "attn1.to_out.0",
            true,
            LOW,
        )
    }

    pub(super) fn block(
        &mut self,
        weights: &Parameters,
        parts: &Tensor,
        rope: &Rotary,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let value = self.attention(weights, parts, rope)?;
        cancel.bail_if_cancelled()?;
        self.image = mix(&self.image, &value.f_narrow(1, 16, 7168)?, parts, 4)?;
        self.text = mix(&self.text, &value.f_narrow(1, 0, 16)?, parts, 5)?;
        drop(value);
        self.image = feed(weights, &self.image, parts, 0)?;
        self.text = feed(weights, &self.text, parts, 1)?;
        Ok(())
    }

    pub(super) fn output(&self, weights: &Parameters, time: &Tensor) -> Result<Tensor> {
        embedding::project(weights, &self.image, time)
    }
}
