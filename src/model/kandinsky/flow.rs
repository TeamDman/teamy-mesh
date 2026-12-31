use arbitrary::Arbitrary;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use half::f16;
use teamy_cancellation::CancellationScope;

/// Production geometry flow stages at the pinned checkpoint defaults.
#[derive(Arbitrary, Clone, Copy, Debug, Facet, PartialEq, Eq)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Flow {
    Coarse,
    Detail,
}

impl Flow {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Coarse => "coarse",
            Self::Detail => "detail",
        }
    }
    #[must_use]
    pub const fn steps(self) -> u16 {
        match self {
            Self::Coarse => 50,
            Self::Detail => 30,
        }
    }

    #[must_use]
    pub const fn latent_shape(self) -> [usize; 2] {
        match self {
            Self::Coarse => [7471, 32],
            Self::Detail => [32768, 128],
        }
    }

    /// Shift 3 with a terminal zero. Reproduce the two-sided float32 linspace
    /// before warping, avoiding a second rounding near the end of the range.
    #[must_use]
    pub fn sigmas(self) -> Vec<f32> {
        let n = self.steps();
        let step = -1. / f32::from(n);
        (0..=n)
            .map(|i| {
                let t = if i < n / 2 {
                    step.mul_add(f32::from(i), 1.)
                } else {
                    -step * f32::from(n - i)
                };
                3. * t / (1. + 2. * t)
            })
            .collect()
    }

    /// Advance a float32 latent with half precision predictions. Inside the
    /// guidance interval the update is float32. Outside it, round both the
    /// scalar and the increment to half. The caller must discard a partially advanced state on cancel.
    ///
    /// # Errors
    /// Reject a missing or unexpected negative prediction, invalid step,
    /// non-finite update, mismatched lengths or a cancelled scope.
    pub fn advance(
        self,
        index: usize,
        sample: &mut [f32],
        positive: &[f16],
        negative: Option<&[f16]>,
        cancel: &CancellationScope,
    ) -> Result<()> {
        cancel.bail_if_cancelled()?;
        ensure!(
            index < usize::from(self.steps()),
            "Geometry step outside the schedule"
        );
        let sigmas = self.sigmas();
        let sigma = sigmas[index];
        let delta = sigma - sigmas[index + 1];
        let half_delta = f16::from_f32(delta).to_f32();
        ensure!(
            negative.is_some() == (sigma >= 0.5),
            "Geometry guidance disagrees with the timestep"
        );
        ensure!(
            !sample.is_empty()
                && sample.len() == positive.len()
                && negative.is_none_or(|n| n.len() == sample.len()),
            "Mismatched geometry prediction size"
        );
        for (i, value) in sample.iter_mut().enumerate() {
            if i % 16384 == 0 {
                cancel.bail_if_cancelled()?;
            }
            let prediction = positive[i].to_f32();
            let increment = if let Some(neg) = negative {
                delta * (prediction + 3. * (prediction - neg[i].to_f32()))
            } else {
                f16::from_f32(half_delta * prediction).to_f32()
            };
            *value -= increment;
            ensure!(value.is_finite(), "Non-finite geometry update");
        }
        Ok(())
    }
}
