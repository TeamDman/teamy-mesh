//! A bounded online softmax diagnostic. Traverse complete key tiles and
//! rescale the running numerator and denominator whenever the maximum rises.
//! This changes neither the worker nor the output used by a diagnostic pass.
use eyre::Result;
use eyre::ensure;
use std::f64::consts::LOG2_E;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

struct Accumulation {
    maximum: Tensor,
    denominator: Tensor,
    numerator: Tensor,
}

fn product(left: &Tensor, right: &Tensor) -> Result<Tensor> {
    if left.f_kind()? == Kind::Float {
        return Ok(left.f_bmm(right)?);
    }
    Ok(left.f_bmm_dtype(right, Kind::Float)?)
}

pub(super) fn online(
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    width: i64,
    reverse: bool,
    cancel: &CancellationScope,
) -> Result<Tensor> {
    cancel.bail_if_cancelled()?;
    let (heads, queries, channels) = query.size3()?;
    let (groups, length, features) = keys.size3()?;
    let kind = query.f_kind()?;
    ensure!(
        heads == groups
            && channels == features
            && keys.size() == values.size()
            && (1..=12).contains(&heads)
            && (1..=4096).contains(&length)
            && (1..=4096).contains(&queries)
            && (1..=128).contains(&channels)
            && matches!(width, 32 | 64 | 128)
            && kind == keys.f_kind()?
            && kind == values.f_kind()?
            && query.device() == keys.device()
            && query.device() == values.device()
            && matches!(
                (kind, query.device()),
                (Kind::Float, Device::Cpu) | (Kind::BFloat16, Device::Cuda(0))
            ),
        "Unsupported attention study dimensions or arithmetic"
    );
    let q = query.f_contiguous()?;
    let k = keys.f_contiguous()?;
    let v = values.f_contiguous()?;
    let scale = LOG2_E / f64::from(u32::try_from(channels)?).sqrt();
    let opts = (Kind::Float, query.device());
    let mut run = Accumulation {
        maximum: Tensor::f_full([heads, queries, 1], f64::NEG_INFINITY, opts)?,
        denominator: Tensor::f_zeros([heads, queries, 1], opts)?,
        numerator: Tensor::f_zeros([heads, queries, channels], opts)?,
    };
    let blocks = (length + width - 1) / width;
    for index in 0..blocks {
        cancel.bail_if_cancelled()?;
        let block = if reverse { blocks - 1 - index } else { index };
        let start = block * width;
        let count = width.min(length - start);
        let tile = k.f_narrow(1, start, count)?.f_transpose(1, 2)?;
        let logits = product(&q, &tile)?;
        let maximum = run.maximum.f_maximum(&logits.f_amax([-1], true)?)?;
        let alpha = run.maximum.f_sub(&maximum)?.f_mul_scalar(scale)?.f_exp2()?;
        let weight = logits
            .f_mul_scalar(scale)?
            .f_sub(&maximum.f_mul_scalar(scale)?)?
            .f_exp2()?;
        let mass = weight.f_sum_dim_intlist(&[-1_i64][..], true, Kind::Float)?;
        let impact = product(&weight.f_to_kind(kind)?, &v.f_narrow(1, start, count)?)?;
        run = Accumulation {
            maximum,
            denominator: run.denominator.f_mul(&alpha)?.f_add(&mass)?,
            numerator: run.numerator.f_mul(&alpha)?.f_add(&impact)?,
        };
    }
    cancel.bail_if_cancelled()?;
    Ok(run.numerator.f_div(&run.denominator)?.f_to_kind(kind)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn all_keys_contribute_in_either_order_with_a_partial_tile() -> Result<()> {
        tch::set_num_threads(1);
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let sample = |n: i64| -> Result<Tensor> {
                Ok(Tensor::f_arange(2 * n * 8, (Kind::Float, Device::Cpu))?
                    .f_reshape([2, n, 8])?
                    .f_mul_scalar(0.43)?)
            };
            let q = sample(37)?.f_sin()?;
            let k = sample(157)?.f_cos()?;
            let v = sample(157)?.f_mul_scalar(0.23)?.f_sin()?;
            let expected = Tensor::f_scaled_dot_product_attention::<&Tensor>(
                &q, &k, &v, None, 0.0, false, None, false,
            )?;
            for width in [32, 64, 128] {
                for order in [false, true] {
                    let actual = online(&q, &k, &v, width, order, &cancel)?;
                    assert!(actual.f_allclose(&expected, 1e-5, 1e-6, false)?);
                }
            }
            let _ = online(&q, &k, &v, 0, true, &cancel).expect_err("No empty tiles");
            let _ = online(&q, &k, &q, 64, true, &cancel).expect_err("Keys and values must align");
            cancel.request_cancel("test");
            let _ = online(&q, &k, &v, 64, true, &cancel).expect_err("Check cancellation");
            Ok(())
        })
    }

    #[test]
    fn large_scores_keep_a_finite_normalization() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let q = Tensor::f_full([1, 2, 8], 1e3, (Kind::Float, Device::Cpu))?;
            let k = Tensor::f_arange(96, (Kind::Float, Device::Cpu))?
                .f_reshape([1, 96, 1])?
                .f_repeat([1, 1, 8])?;
            for order in [false, true] {
                let result = online(&q, &k, &k, 32, order, &cancel)?;
                assert!(result.f_equal(&q.f_full_like(95.0)?)?);
            }
            Ok(())
        })
    }
}
