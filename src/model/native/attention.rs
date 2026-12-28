use crate::model::Attention;
use eyre::Result;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// Chunk only queries. Every row still sees every key, including all prefix tokens.
/// The explicit path thus uses bounded scratch even at 4101 tokens.
pub(super) fn attend(
    mode: Attention,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cancel: &CancellationScope,
) -> Result<Tensor> {
    let mut parts = Vec::new();
    let count = q.size4()?.2;
    let channels = u32::try_from(q.size4()?.3)?;
    let scale = 1.0 / f64::from(channels).sqrt();
    let transposed = k.f_transpose(-2, -1)?;
    for offset in (0..count).step_by(128) {
        cancel.bail_if_cancelled()?;
        let rows = q.f_narrow(2, offset, (count - offset).min(128))?;
        let output = match mode {
            Attention::Sdpa => Tensor::f_scaled_dot_product_attention::<&Tensor>(
                &rows, k, v, None, 0.0, false, None, false,
            )?,
            Attention::Explicit => rows
                .f_matmul(&transposed)?
                .f_mul_scalar(scale)?
                .f_softmax(-1, Kind::Float)?
                .f_to_kind(v.f_kind()?)?
                .f_matmul(v)?,
        };
        parts.push(output);
    }
    Ok(Tensor::f_cat(&parts, 2)?)
}

// Linux can choose a different fused SDPA kernel than Windows. Capture
// LibTorch's selection for the actual batch, shape, strides and dtype.
// Keep full attention out of the worker and reject the quadratic math path.
fn fused_backend(choice: i64) -> Result<&'static str> {
    // LibTorch 2.11 ATen/SDPBackend.h
    match choice {
        1 => Ok("flash"),
        2 => Ok("efficient"),
        3 => Ok("cudnn"),
        _ => Err(eyre::eyre!(
            "No qualified fused attention for this tensor (backend {choice})"
        )),
    }
}

pub(super) fn attend_full(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cancel: &CancellationScope,
) -> Result<(Tensor, &'static str)> {
    cancel.bail_if_cancelled()?;
    eyre::ensure!(
        q.device() == tch::Device::Cuda(0) && q.f_kind()? == Kind::BFloat16,
        "Full query control requires CUDA bfloat16"
    );
    let choice =
        Tensor::f_internal_fused_sdp_choice::<&Tensor>(q, k, v, None, 0.0, false, None, false)?;
    let backend = fused_backend(choice)?;
    cancel.bail_if_cancelled()?;
    let result =
        Tensor::f_scaled_dot_product_attention::<&Tensor>(q, k, v, None, 0.0, false, None, false)?;
    Ok((result, backend))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn full_queries_require_a_known_fused_kernel_and_an_eligible_device() -> Result<()> {
        for choice in [-1, 0, 4, 5] {
            let _ = fused_backend(choice).expect_err("Reject unqualified attention backend");
        }
        for (choice, name) in [(1, "flash"), (2, "efficient"), (3, "cudnn")] {
            assert_eq!(fused_backend(choice)?, name);
        }
        let q = Tensor::f_zeros([2, 1, 2, 8], (Kind::BFloat16, Device::Cpu))?;
        CancellationToken::new().with_scope(|cancel| {
            let _ = attend_full(&q, &q, &q, &cancel).expect_err("Reject CPU full query control");
            Ok(())
        })
    }

    #[test]
    fn query_chunks_include_all_keys_and_use_the_head_width() -> Result<()> {
        tch::set_num_threads(1);
        let sample = |n| -> Result<Tensor> {
            Ok(Tensor::f_arange(n * 2 * 8, (Kind::Float, Device::Cpu))?
                .f_sin()?
                .f_reshape([1, 2, n, 8])?)
        };
        let q = sample(135)?;
        let k = sample(143)?;
        let v = k.f_cos()?;
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let expected = Tensor::f_scaled_dot_product_attention::<&Tensor>(
                &q, &k, &v, None, 0.0, false, None, false,
            )?;
            for mode in [Attention::Sdpa, Attention::Explicit] {
                let actual = attend(mode, &q, &k, &v, &cancel)?;
                assert!(actual.f_allclose(&expected, 1e-5, 1e-6, false)?);
            }
            Ok(())
        })
    }
}
