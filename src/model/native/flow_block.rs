use super::Weights;
use super::coarse_control::POSITIONS;
use super::flow_attention::FlowAttention;
use super::operator_probe::Recorder;
use super::projection::Projection;
use super::spatial_rotation::SpatialRotation;
use eyre::Result;
use eyre::ensure;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct FlowBlock<'a> {
    pub(super) weights: &'a Weights,
    pub(super) prefix: String,
    pub(super) rotation: &'a SpatialRotation,
    pub(super) cancel: &'a CancellationScope,
    pub(super) trace: Recorder<'a>,
    pub(super) attention: &'a FlowAttention,
    pub(super) full_mlp: bool,
}

const EPSILON: f64 = 1e-6;

fn modulate(
    x: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    trace: Recorder<'_>,
    label: &str,
) -> Result<Tensor> {
    let norm = x.f_layer_norm::<&Tensor>([x.size3()?.2], None, None, EPSILON, false)?;
    trace.record(label, &norm)?;
    Ok(shift.f_addcmul(&norm, &scale.f_add_scalar(1.0)?)?)
}

impl FlowBlock<'_> {
    pub(super) fn forward(
        &self,
        x: &Tensor,
        modulation: &Tensor,
        context: &Tensor,
    ) -> Result<Tensor> {
        self.cancel.bail_if_cancelled()?;
        let w = self.weights;
        let prefix = &self.prefix;
        let channels = x.size3()?.2;
        let kind = x.f_kind()?;
        let shifts = w
            .get(&format!("{prefix}.modulation"))?
            .f_to_kind(kind)?
            .f_add(modulation)?
            .f_unsqueeze(1)?
            .f_chunk(6, -1)?;
        let [
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ] = shifts.as_slice()
        else {
            eyre::bail!("Expected six affine parameters");
        };
        let trace = self.trace;
        let h = {
            let input = modulate(x, shift_msa, scale_msa, trace, "norm-1")?;
            trace.record("self-input", &input)?;
            self.attention(&input, None)?
        };
        let x = x.f_addcmul(&h, gate_msa)?;
        drop(h);
        trace.record("self-residual", &x)?;
        let normalized = x.f_layer_norm(
            [channels],
            Some(&w.get(&format!("{prefix}.norm2.weight"))?.f_to_kind(kind)?),
            Some(&w.get(&format!("{prefix}.norm2.bias"))?.f_to_kind(kind)?),
            EPSILON,
            false,
        )?;
        trace.record("norm-2", &normalized)?;
        let cross = self.attention(&normalized, Some(context))?;
        let x = x.f_add(&cross)?;
        drop(cross);
        drop(normalized);
        trace.record("cross-residual", &x)?;
        let h = modulate(&x, shift_mlp, scale_mlp, trace, "norm-3")?;
        trace.record("mlp-input", &h)?;
        self.cancel.bail_if_cancelled()?;
        let name = format!("{prefix}.mlp.mlp");
        // The full-width comparison applies only to the explicit paired
        // diagnostic. Regular workers use chunks of at most 512 positions.
        let chunk = if self.full_mlp {
            let n = h.size3()?.1;
            ensure!(
                n == 4096 || (1..=POSITIONS).contains(&n),
                "Unexpected full MLP control length"
            );
            n
        } else {
            512
        };
        let expand = Projection::new(w, &format!("{name}.0"), true, kind)?;
        let contract = Projection::new(w, &format!("{name}.2"), true, kind)?;
        let parts = h
            .f_split(chunk, 1)?
            .into_iter()
            .map(|part| -> Result<Tensor> {
                self.cancel.bail_if_cancelled()?;
                let up = expand.apply(&part)?.f_gelu("tanh")?;
                self.cancel.bail_if_cancelled()?;
                contract.apply(&up)
            })
            .collect::<Result<Vec<_>>>()?;
        let output = Tensor::f_cat(&parts, 1)?;
        trace.record("mlp-output", &output)?;
        Ok(x.f_addcmul(&output, gate_mlp)?)
    }

    fn attention(&self, x: &Tensor, context: Option<&Tensor>) -> Result<Tensor> {
        let (batch, tokens, channels) = x.size3()?;
        let w = self.weights;
        let name = if context.is_some() {
            "cross_attn"
        } else {
            "self_attn"
        };
        let prefix = format!("{}.{name}", self.prefix);
        let query_scale = w.get(&format!("{prefix}.q_rms_norm.gamma"))?;
        let key_scale = w.get(&format!("{prefix}.k_rms_norm.gamma"))?;
        let (heads, dim) = query_scale.size2()?;
        ensure!(
            heads * dim == channels && key_scale.size2()? == (heads, dim),
            "Invalid attention width"
        );
        let linear = |input: &Tensor, suffix: &str| -> Result<Tensor> {
            self.cancel.bail_if_cancelled()?;
            Projection::new(w, &format!("{prefix}.{suffix}"), true, input.f_kind()?)?
                .sequence(input, self.cancel)
        };
        let (raw_query, raw_key, raw_value) = if let Some(context) = context {
            let q = linear(x, "to_q")?.f_reshape([batch, tokens, heads, dim])?;
            let kv =
                linear(context, "to_kv")?.f_reshape([batch, context.size3()?.1, 2, heads, dim])?;
            self.trace.record("cross-q-proj", &q)?;
            self.trace.record("cross-kv", &kv)?;
            (q, kv.f_select(2, 0)?, kv.f_select(2, 1)?)
        } else {
            let qkv = linear(x, "to_qkv")?.f_reshape([batch, tokens, 3, heads, dim])?;
            self.trace.record("self-qkv", &qkv)?;
            (
                qkv.f_select(2, 0)?,
                qkv.f_select(2, 1)?,
                qkv.f_select(2, 2)?,
            )
        };
        let cross = context.is_some();
        let normalize = |v: &Tensor, scale: &Tensor, label: &str| -> Result<Tensor> {
            self.cancel.bail_if_cancelled()?;
            // The pinned F.rms_norm leaves epsilon unspecified. This is
            // intentionally different from the LayerNorm epsilon above.
            let norm = v
                .f_rms_norm::<&Tensor>([dim], None, None)?
                .f_mul(&scale.f_to_kind(v.f_kind()?)?)?;
            self.trace.record(label, &norm)?;
            let out = if cross {
                norm
            } else {
                self.rotation.rotate(&norm)?
            };
            Ok(out.f_transpose(1, 2)?)
        };
        let query = normalize(
            &raw_query,
            query_scale,
            if cross { "cross-q" } else { "self-q" },
        )?;
        let key = normalize(
            &raw_key,
            key_scale,
            if cross { "cross-k" } else { "self-k" },
        )?;
        let value = raw_value.f_transpose(1, 2)?.f_contiguous()?;
        drop(raw_query);
        drop(raw_key);
        drop(raw_value);
        let (attended, backend) = self.attention.apply(&query, &key, &value, self.cancel)?;
        let attended = attended
            .f_transpose(1, 2)?
            .f_reshape([batch, tokens, channels])?;
        self.trace.record_with_backend(
            if cross { "cross-heads" } else { "self-heads" },
            &attended,
            backend,
            Some([&query, &key, &value]),
        )?;
        let result = linear(&attended, "to_out")?;
        self.trace
            .record(if cross { "cross-output" } else { "self-output" }, &result)?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tch::Device;
    use tch::Kind;
    use teamy_cancellation::CancellationToken;

    /// Tiny head with q=k=0 has uniform attention. The self path returns the
    /// normalized input mean, the cross path the context mean, then an identity MLP.
    #[test]
    fn gated_residuals_affine_norm_and_cross_context_match_closed_form() -> Result<()> {
        tch::set_num_threads(1);
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let options = (Kind::BFloat16, Device::Cpu);
            let identity = Tensor::f_eye(8, options)?;
            let zero = Tensor::f_zeros([8, 8], options)?;
            let mut params = HashMap::new();
            for (name, weight) in [
                (
                    "self_attn.to_qkv",
                    Tensor::f_cat(&[&zero, &zero, &identity], 0)?,
                ),
                ("self_attn.to_out", identity.shallow_clone()),
                ("cross_attn.to_q", zero.shallow_clone()),
                ("cross_attn.to_kv", Tensor::f_cat(&[&zero, &identity], 0)?),
                ("cross_attn.to_out", identity.shallow_clone()),
                ("mlp.mlp.0", identity.shallow_clone()),
                ("mlp.mlp.2", identity.shallow_clone()),
            ] {
                params.insert(
                    format!("b.{name}.bias"),
                    Tensor::f_zeros([weight.size2()?.0], options)?,
                );
                params.insert(format!("b.{name}.weight"), weight);
            }
            for kind in ["self_attn", "cross_attn"] {
                for head in ["q", "k"] {
                    params.insert(
                        format!("b.{kind}.{head}_rms_norm.gamma"),
                        Tensor::f_ones([1, 8], options)?,
                    );
                }
            }
            params.insert("b.norm2.weight".into(), Tensor::f_ones([8], options)?);
            params.insert("b.norm2.bias".into(), Tensor::f_zeros([8], options)?);
            params.insert("b.modulation".into(), Tensor::f_zeros([48], options)?);
            let weights = Weights::synthetic(params);
            let rotation = SpatialRotation::new(
                &Tensor::f_from_slice(&[0_i32, 0, 0, 0, 1, 2])?.f_reshape([2, 3])?,
                8,
            )?;
            let block = FlowBlock {
                weights: &weights,
                prefix: "b".into(),
                rotation: &rotation,
                trace: Recorder::default(),
                attention: &FlowAttention::Chunked,
                full_mlp: false,
                cancel: &scope,
            };
            let opts = (Kind::Float, Device::Cpu);
            let input = Tensor::f_arange(16, opts)?.f_sin()?.f_reshape([1, 2, 8])?;
            let context = Tensor::f_arange(24, opts)?.f_cos()?.f_reshape([1, 3, 8])?;
            let modulation = Tensor::f_from_slice(&[0_f32, 0., 0.5, 0., 0., 2.])?
                .f_repeat_interleave_self_int(8, 0, None)?
                .f_reshape([1, 48])?;
            let forward = block.forward(&input, &modulation, &context)?;
            let norm = |x: &Tensor| x.f_layer_norm::<&Tensor>([8], None, None, 1e-6, false);
            let average = |x: &Tensor| x.f_mean_dim(&[1_i64][..], true, Kind::Float);
            let residual = input
                .f_add(&average(&norm(&input)?)?.f_mul_scalar(0.5)?)?
                .f_add(&average(&context)?)?;
            let expected = residual.f_add(&norm(&residual)?.f_gelu("tanh")?.f_mul_scalar(2.0)?)?;
            assert!(expected.f_allclose(&forward, 1e-5, 1e-6, false)?);
            scope.request_cancel("test");
            let _ = block
                .forward(&input, &modulation, &context)
                .expect_err("cancel inside the model");
            Ok(())
        })
    }
}
