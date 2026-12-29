//! Single-branch high-resolution flow. The at-most 13,469-position
//! hidden state stays on the host or in bounded CUDA pages. Linear, layer norm and
//! feed-forward projections use bounded pages. Global attention still sees
//! every key exactly once, with one softmax across both pages.
use super::Sampling;
use super::Weights;
use super::activation::Activation;
use super::activation::ranges;
use super::euler::update_tensor;
use super::flow::time_embedding;
use super::operator_probe::Recorder;
use super::page_plan::PagePlan;
use super::spatial_rotation::SpatialRotation;
use super::stream_control::PAGE;
use super::stream_control::POSITIONS;
use super::stream_trace::TracePages;
use super::warp::Warp;
use crate::model::EulerStep;
use crate::model::StructureEvaluation;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const GPU: Device = Device::Cuda(0);
const KIND: Kind = Kind::BFloat16;
const WIDTH: i64 = 1536;
const HEADS: i64 = 12;
const DIM: i64 = 128;
const EPSILON: f64 = 1e-6;

fn modulate(
    x: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    trace: &mut TracePages<'_>,
    label: &'static str,
) -> Result<Tensor> {
    let norm = x.f_layer_norm::<&Tensor>([WIDTH], None, None, EPSILON, false)?;
    trace.record(label, &norm)?;
    Ok(shift.f_addcmul(&norm, &scale.f_add_scalar(1.0)?)?)
}

struct Block<'a> {
    weights: &'a Weights,
    prefix: String,
    rotation: &'a SpatialRotation,
    attention: &'a Warp,
    pad_projection: bool,
    cache_qkv: bool,
    cache_residual: bool,
    trace: Recorder<'a>,
    cancel: &'a CancellationScope,
}

/// Row-independent GEMMs can choose different reductions at different
/// lengths. Mask padding by slicing the result before moving it to CPU.
fn trial(
    input: &Tensor,
    rows: i64,
    cancel: &CancellationScope,
    project: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    ensure!((1..=8192).contains(&rows), "Invalid trial projection page");
    let mut pages = Vec::new();
    for chunk in input.f_split(rows, 1)? {
        cancel.bail_if_cancelled()?;
        let count = chunk.size3()?.1;
        let page = chunk
            .f_constant_pad_nd([0, 0, 0, rows - count])?
            .f_to_device(GPU)?;
        pages.push(
            project(&page)?
                .f_narrow(1, 0, count)?
                .f_to_device(Device::Cpu)?,
        );
    }
    Ok(Tensor::f_cat(&pages, 1)?)
}

impl Block<'_> {
    fn parameter(&self, key: &str) -> Result<Tensor> {
        Ok(self
            .weights
            .get(&format!("{}.{key}", self.prefix))?
            .f_to_kind(KIND)?)
    }

    fn linear(&self, input: &Tensor, key: &str) -> Result<Tensor> {
        self.cancel.bail_if_cancelled()?;
        self.weights
            .linear(input, &format!("{}.{key}", self.prefix), true)
    }

    fn normalize(&self, input: &Tensor, key: &str) -> Result<Tensor> {
        Ok(input
            .f_rms_norm::<&Tensor>([DIM], None, None)?
            .f_mul(&self.parameter(key)?)?)
    }

    fn self_attention(&self, x: &Activation, shift: &Tensor, scale: &Tensor) -> Result<Activation> {
        let mut trace = TracePages::new(self.trace);
        let destination = if self.cache_qkv { GPU } else { Device::Cpu };
        let mut queries = Vec::new();
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for (at, rows) in ranges(x.rows()?)? {
            self.cancel.bail_if_cancelled()?;
            let page = x.page(at, rows)?;
            let prepared = modulate(&page, shift, scale, &mut trace, "norm-1")?;
            trace.record("self-input", &prepared)?;
            let projection = self
                .linear(&prepared, "self_attn.to_qkv")?
                .f_reshape([1, rows, 3, HEADS, DIM])?;
            trace.record("self-qkv", &projection)?;
            let rotation = self.rotation.page(at, rows)?;
            let mut operand = |item: i64, key: &str| -> Result<Tensor> {
                let norm = self.normalize(&projection.f_select(2, item)?, key)?;
                trace.record(if item == 0 { "self-q" } else { "self-k" }, &norm)?;
                Ok(rotation
                    .rotate(&norm)?
                    .f_transpose(1, 2)?
                    .f_contiguous()?
                    .f_to_device(destination)?)
            };
            queries.push(operand(0, "self_attn.q_rms_norm.gamma")?);
            keys.push(operand(1, "self_attn.k_rms_norm.gamma")?);
            values.push(
                projection
                    .f_select(2, 2)?
                    .f_transpose(1, 2)?
                    .f_contiguous()?
                    .f_to_device(destination)?,
            );
        }
        trace.publish(&["norm-1", "self-input", "self-qkv", "self-q", "self-k"])?;
        if self.cache_qkv {
            let inputs = [queries.as_slice(), keys.as_slice(), values.as_slice()];
            let joined = if self.cache_residual {
                let parts = self.attention.cached_pages(inputs, self.cancel)?;
                Activation::attention(x.rows()?, &parts)?
            } else {
                let output = self.attention.cached(inputs, self.cancel)?;
                Activation::Host(output.f_transpose(1, 2)?.f_reshape([1, -1, WIDTH])?)
            };
            if self.trace.observing() {
                let host = |pages: Vec<Tensor>| -> Result<Tensor> {
                    let parts = pages
                        .into_iter()
                        .map(|t| t.f_to_device(Device::Cpu))
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok(Tensor::f_cat(&parts, 2)?)
                };
                let operands = [host(queries)?, host(keys)?, host(values)?];
                self.trace.record_with_backend(
                    "self-heads",
                    &joined.host(self.cancel)?,
                    Some("warp-21"),
                    Some(operands.each_ref()),
                )?;
            }
            return Ok(joined);
        }
        let query = Tensor::f_cat(&queries, 2)?;
        let key = Tensor::f_cat(&keys, 2)?;
        let value = Tensor::f_cat(&values, 2)?;
        drop((queries, keys, values));
        let output = self.attention.stream([&query, &key, &value], self.cancel)?;
        let joined = output.f_transpose(1, 2)?.f_reshape([1, -1, WIDTH])?;
        self.trace.record_with_backend(
            "self-heads",
            &joined,
            Some("warp-21"),
            Some([&query, &key, &value]),
        )?;
        Ok(Activation::Host(joined))
    }

    fn condition(&self, context: &Tensor, trace: &mut TracePages<'_>) -> Result<(Tensor, Tensor)> {
        let pair = self
            .linear(context, "cross_attn.to_kv")?
            .f_reshape([1, 4101, 2, HEADS, DIM])?;
        trace.record("cross-kv", &pair)?;
        let key = self.normalize(&pair.f_select(2, 0)?, "cross_attn.k_rms_norm.gamma")?;
        trace.record("cross-k", &key)?;
        Ok((
            key.f_transpose(1, 2)?,
            pair.f_select(2, 1)?.f_transpose(1, 2)?,
        ))
    }

    fn cross_attention(
        &self,
        x: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        trace: &mut TracePages<'_>,
    ) -> Result<Tensor> {
        let norm = x.f_layer_norm(
            [WIDTH],
            Some(&self.parameter("norm2.weight")?),
            Some(&self.parameter("norm2.bias")?),
            EPSILON,
            false,
        )?;
        trace.record("norm-2", &norm)?;
        let raw = self
            .linear(&norm, "cross_attn.to_q")?
            .f_reshape([1, -1, HEADS, DIM])?;
        trace.record("cross-q-proj", &raw)?;
        let query = self.normalize(&raw, "cross_attn.q_rms_norm.gamma")?;
        trace.record("cross-q", &query)?;
        let query = query.f_transpose(1, 2)?;
        let heads = self.attention.stream([&query, keys, values], self.cancel)?;
        let joined = heads.f_transpose(1, 2)?.f_reshape([1, -1, WIDTH])?;
        trace.record("cross-heads", &joined)?;
        self.linear(&joined, "cross_attn.to_out")
    }

    fn mlp(&self, input: &Tensor) -> Result<Tensor> {
        let expanded = self.linear(input, "mlp.mlp.0")?.f_gelu("tanh")?;
        self.linear(&expanded, "mlp.mlp.2")
    }

    fn forward(&self, x: &Activation, modulation: &Tensor, context: &Tensor) -> Result<Activation> {
        let parts = self
            .parameter("modulation")?
            .f_add(modulation)?
            .f_unsqueeze(1)?
            .f_chunk(6, -1)?;
        let [shift, scale, gate, shift_mlp, scale_mlp, gate_mlp] = parts.as_slice() else {
            eyre::bail!("Expected six affine parameters");
        };
        let attention = self.self_attention(x, shift, scale)?;
        let mut trace = TracePages::new(self.trace);
        let (key, value) = self.condition(context, &mut trace)?;
        let result = x.map(self.cache_residual, self.cancel, |at, page| {
            let joined = attention.page(at, page.size3()?.1)?;
            let projected = self.linear(&joined, "self_attn.to_out")?;
            trace.record("self-output", &projected)?;
            let residual = page.f_addcmul(&projected, gate)?;
            trace.record("self-residual", &residual)?;
            let cross = self.cross_attention(&residual, &key, &value, &mut trace)?;
            trace.record("cross-output", &cross)?;
            let x = residual.f_add(&cross)?;
            trace.record("cross-residual", &x)?;
            let h = modulate(&x, shift_mlp, scale_mlp, &mut trace, "norm-3")?;
            trace.record("mlp-input", &h)?;
            // Attention and normalization never see the extra rows. A
            // projection has no cross-row dependencies, so discard them
            // immediately after using the full-page reduction order.
            let count = h.size3()?.1;
            let rows = i64::try_from(PAGE)?;
            let output = if self.pad_projection && count < rows {
                self.mlp(&h.f_constant_pad_nd([0, 0, 0, rows - count])?)?
                    .f_narrow(1, 0, count)?
            } else {
                self.mlp(&h)?
            };
            trace.record("mlp-output", &output)?;
            Ok(x.f_addcmul(&output, gate_mlp)?)
        })?;
        trace.publish_cross(&key, &value, |input, rows| {
            trial(input, rows, self.cancel, |page| self.mlp(page))
        })?;
        Ok(result)
    }
}

fn pad_output(evaluation: Option<StructureEvaluation>) -> bool {
    matches!(
        evaluation,
        Some(
            StructureEvaluation::WarpFixed
                | StructureEvaluation::WarpFixedFma
                | StructureEvaluation::WarpCachedFma
                | StructureEvaluation::WarpDeviceFma
                | StructureEvaluation::WarpPackedFma
                | StructureEvaluation::WarpBatchedFma
        )
    )
}

pub(super) fn velocity(
    weights: &Weights,
    job: &Sampling,
    time: f32,
    image: &Tensor,
    (kernel, trace): (&Warp, Recorder<'_>),
    mut complete: impl FnMut(u64) -> Result<()>,
    cancel: &CancellationScope,
) -> Result<Tensor> {
    cancel.bail_if_cancelled()?;
    ensure!(
        image.size3()? == (1, 4101, 1024)
            && image.f_kind()? == KIND
            && image.device() == GPU
            && job.state.device() == Device::Cpu
            && (1..=POSITIONS).contains(&job.checkpoint.tokens)
            && job.state.size3()?.2 == i64::try_from(job.checkpoint.tokens)?,
        "Expected single-branch high-resolution inputs"
    );
    let mut input = job
        .state
        .f_transpose(1, 2)?
        .f_contiguous()?
        .f_to_kind(KIND)?;
    if let Some(shape) = &job.shape {
        input = Tensor::f_cat(&[&input, shape], -1)?;
    }
    let first = trace.first();
    first.record("condition", image)?;
    trace.record("tokens", &input)?;
    let plan = PagePlan::for_checkpoint(&job.checkpoint)?;
    let cache_residual = plan.residual();
    let mut x = Activation::Host(input).map(cache_residual, cancel, |_, page| {
        weights.linear(page, "input_layer", true)
    })?;
    if first.observing() {
        first.record("input", &x.host(cancel)?)?;
    }
    let t = time_embedding(time, KIND, 1, GPU)?;
    trace.record("frequency", &t)?;
    let hidden = weights.linear(&t, "t_embedder.mlp.0", true)?.f_silu()?;
    let clock = weights.linear(&hidden, "t_embedder.mlp.2", true)?;
    first.record("clock", &clock)?;
    let modulation = weights.linear(&clock.f_silu()?, "adaLN_modulation.1", true)?;
    first.record("modulation", &modulation)?;
    for index in 0..30 {
        let block = Block {
            weights,
            prefix: format!("blocks.{index}"),
            rotation: &job.rotation,
            attention: kernel,
            cache_residual,
            cache_qkv: plan.layout.is_some(),
            pad_projection: pad_output(job.checkpoint.evaluation)
                || job.checkpoint.evaluation == Some(StructureEvaluation::WarpPadded),
            trace: first.only(index == 0),
            cancel,
        };
        x = block.forward(&x, &modulation, image)?;
        if first.observing() {
            first.block(index + 1, &x.host(cancel)?)?;
        }
        complete(index + 1)?;
    }
    let mut joined = TracePages::new(first);
    let prediction = x
        .map(false, cancel, |_, page| {
            let norm = page.f_layer_norm::<&Tensor>([WIDTH], None, None, 1e-5, false)?;
            joined.record("final-norm", &norm)?;
            let count = norm.size3()?.1;
            let rows = i64::try_from(PAGE)?;
            if pad_output(job.checkpoint.evaluation) && count < rows {
                let padded = norm.f_constant_pad_nd([0, 0, 0, rows - count])?;
                Ok(weights
                    .linear(&padded, "out_layer", true)?
                    .f_narrow(1, 0, count)?)
            } else {
                weights.linear(&norm, "out_layer", true)
            }
        })?
        .host(cancel)?;
    if first.observing() {
        let input = joined.take("final-norm")?;
        first.record("final-norm", &input)?;
        first.record("velocity", &prediction)?;
        first.projections(|rows| {
            trial(&input, rows, cancel, |page| {
                weights.linear(page, "out_layer", true)
            })
        })?;
    } else {
        trace.record("velocity", &prediction)?;
    }
    Ok(prediction
        .f_transpose(1, 2)?
        .f_contiguous()?
        .f_to_kind(Kind::Float)?)
}

pub(super) fn advance(
    x: &Tensor,
    velocity: &Tensor,
    negative: Option<&Tensor>,
    step: EulerStep,
    rescale: f32,
) -> Result<Tensor> {
    ensure!(
        negative.is_none() && step.guidance <= 1.0 && rescale == 0.0,
        "A streamed step must be independent per row"
    );
    let mut parts = Vec::new();
    for (at, rows) in ranges(x.size3()?.2)? {
        let input = x.f_narrow(2, at, rows)?.f_contiguous()?;
        let page = velocity
            .f_narrow(2, at, rows)?
            .f_contiguous()?
            .f_to_device(GPU)?;
        parts.push(update_tensor(&input, &page, None, step, rescale)?);
    }
    Ok(Tensor::f_cat(&parts, 2)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn activation_pages_cover_partial_heads_boundaries_and_tails_once() -> Result<()> {
        for count in [1, 15, 16, 17, 1024, 4101, 8191, 8192, 8193, 13422, 13469] {
            let mut covered = 0;
            for (at, n) in ranges(count)? {
                assert_eq!(at, covered);
                assert!((1..=8192).contains(&n));
                covered += n;
            }
            assert_eq!(covered, count);
        }
        assert!(ranges(0).is_err() && ranges(13470).is_err());
        Ok(())
    }
}
