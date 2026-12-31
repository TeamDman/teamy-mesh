use super::super::trace::Trace;
use super::GPU;
use super::LOW;
use eyre::Result;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// An integer training-time schedule plus the dynamic linear sigma
/// shift for a 96 by 64 patch grid. Guidance and Euler rounding remain
/// separate just as in the paired BF16 checkpoint run.
pub(super) struct Schedule {
    pub(super) timesteps: Tensor,
    pub(super) sigmas: Tensor,
}

fn coefficients() -> ([f32; 20], [f32; 21]) {
    let mut times = [0.; 20];
    let mut sigmas = [0.; 21];
    let mu = 3.924_234_6_f32; // sqrt(6144 / 256) * 0.75 + 0.25
    for i in 0_u16..20 {
        let t = (19_000 - 999 * i) / 19;
        let p = usize::from(i);
        times[p] = f32::from(t);
        let f = times[p] / 1000.;
        sigmas[p] = mu / (mu + (f.recip() - 1.));
    }
    (times, sigmas)
}

impl Schedule {
    pub(super) fn new(trace: &mut Trace<'_>, cancel: &CancellationScope) -> Result<Self> {
        let (times, sigmas) = coefficients();
        let timesteps = Tensor::f_from_slice(&times)?.f_to_device(GPU)?;
        let sigmas = Tensor::f_from_slice(&sigmas)?.f_to_device(GPU)?;
        trace.record("timesteps", &timesteps, false, cancel)?;
        trace.record("sigmas", &sigmas, false, cancel)?;
        Ok(Self { timesteps, sigmas })
    }
    pub(super) fn guide(positive: &Tensor, negative: &Tensor) -> Result<Tensor> {
        let delta = positive.f_sub(negative)?;
        let guided = |offset: i64, weight: f64| -> Result<Tensor> {
            Ok(negative
                .f_narrow(1, offset, 16)?
                .f_add(&delta.f_narrow(1, offset, 16)?.f_mul_scalar(weight)?)?)
        };
        Ok(Tensor::f_cat(&[guided(0, 2.5_f64)?, guided(16, 1.5)?], 1)?)
    }
    pub(super) fn step(&self, index: i64, current: &Tensor, output: &Tensor) -> Result<Tensor> {
        let delta = self
            .sigmas
            .f_get(index + 1)?
            .f_sub(&self.sigmas.f_get(index)?)?;
        let sample = current.f_to_kind(Kind::Float)?;
        Ok(sample.f_add(&delta.f_mul(output)?)?.f_to_kind(LOW)?)
    }
}

#[cfg(test)]
mod tests {
    use super::coefficients;
    use sha2::Digest;
    use sha2::Sha256;
    #[test]
    fn schedule_matches_the_float32_caddy_trajectory() {
        let (t, s) = coefficients();
        let digest = |values: &[f32]| {
            format!(
                "{:x}",
                Sha256::digest(
                    values
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>()
                )
            )
        };
        assert_eq!(
            digest(&t),
            "deac9d15d673e1f51a7bbc8ff9542bb88afc36bcfd819aa2b69e4940fafad506"
        );
        assert_eq!(
            digest(&s),
            "ae4cd78ed11fe58dfc71d80d17659783127682946513d5cd384c05cd43d292d7"
        );
    }
}
