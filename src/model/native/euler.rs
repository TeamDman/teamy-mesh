use crate::model::EulerStep;
use eyre::Result;
use eyre::ensure;
use std::sync::Mutex;
use tch::Device;
use tch::Kind;
use tch::Tensor;

/// The isolated native CLI controls the process-wide CPU RNG. Serialize seeding
/// with the draw. A host that shares `LibTorch`'s RNG must coordinate its use.
pub(super) fn noise(
    seed: u32,
    tokens: i64,
    pass: Option<&super::cuda_pass::CudaPass>,
) -> Result<Tensor> {
    static DRAW: Mutex<()> = Mutex::new(());
    if pass.is_none() {
        super::require_cpu()?;
    }
    // LibTorch exposes a process-global seed. Serialize this seed/draw pair for
    // Mesh callers. Hosts using independent RNG consumers should use the worker.
    let _guard = DRAW
        .lock()
        .map_err(|e| eyre::eyre!("Failed to lock the sampler random generator: {e}"))?;
    tch::manual_seed(i64::from(seed));
    Ok(Tensor::f_randn(
        [1, 32, tokens],
        (Kind::Float, Device::Cpu),
    )?)
}

/// Each model predicts velocity. The guidance chain rescales the *denoised* estimate
/// over the full sample, including the 24 structure channels with zero velocity.
pub(super) fn update(
    x: &Tensor,
    positive: &Tensor,
    negative: Option<&Tensor>,
    step: EulerStep,
    rescale: f32,
) -> Result<Tensor> {
    let sigma = f64::from(step.sigma);
    let denoise = |v: &Tensor| -> Result<Tensor> { Ok(x.f_sub(&v.f_mul_scalar(sigma)?)?) };
    let cond = denoise(positive)?;
    let guided = if let Some(velocity) = negative {
        let uncond = denoise(velocity)?;
        uncond.f_add(
            &cond
                .f_sub(&uncond)?
                .f_mul_scalar(f64::from(step.guidance))?,
        )?
    } else {
        ensure!(step.guidance <= 1.0, "Missing negative branch");
        cond.shallow_clone()
    };
    let predicted = if rescale > 0.0 {
        let ratio = cond
            .f_std(true)?
            .f_div(&guided.f_std(true)?.f_clamp_min(1e-8)?)?;
        let r = f64::from(rescale);
        let blended = guided
            .f_mul(&ratio)?
            .f_mul_scalar(r)?
            .f_add(&guided.f_mul_scalar(1.0 - r)?)?;
        x.f_sub(&x.f_sub(&blended)?)?
    } else {
        guided
    };
    let derivative = x.f_sub(&predicted)?.f_div_scalar(sigma)?;
    Ok(x.f_add(&derivative.f_mul_scalar(f64::from(step.next_sigma - step.sigma))?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rescales_denoised_values_with_all_channels() -> Result<()> {
        let x = Tensor::f_from_slice(&[1_f32, 2., 3., 4.])?;
        let cond = Tensor::f_from_slice(&[2_f32, 2., 0., 0.])?;
        let neg = Tensor::f_from_slice(&[-2_f32, 2., 0., 0.])?;
        let step = EulerStep {
            sigma: 0.5,
            next_sigma: 0.,
            timestep: 500.,
            guidance: 2.,
        };
        // x0+ = [0,1,3,4], x0- = [2,1,3,4]. Population sums of squared deviations
        // are 10 and 21. The Bessel correction is common to both standard deviations.
        let ratio = (10_f64 / 21.).sqrt();
        let expected =
            Tensor::f_from_slice(&[-2_f32, 1., 3., 4.])?.f_mul_scalar(0.7 * ratio + 0.3)?;
        assert!(
            update(&x, &cond, Some(&neg), step, 0.7)?.f_allclose(&expected, 1e-6, 1e-6, false)?
        );
        let _ = update(&x, &cond, None, step, 0.7).expect_err("missing branch");
        let single = EulerStep {
            guidance: 1.,
            next_sigma: 0.25,
            ..step
        };
        let y = update(&x, &cond, None, single, 0.0)?;
        assert!(y.f_equal(&Tensor::f_from_slice(&[0.5_f32, 1.5, 3., 4.])?)?);
        Ok(())
    }
}
