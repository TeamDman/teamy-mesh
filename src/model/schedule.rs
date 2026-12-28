use super::EulerStep;
use super::Stage;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use facet::Facet;

/// The pinned image workflow. No model or worker is needed to inspect the schedule.
#[derive(Clone, Debug, Facet, PartialEq)]
pub struct Schedule {
    pub stage: Stage,
    pub variant: Variant,
    pub scheduler: String,
    pub seed: u32,
    pub shift: f32,
    pub rescale: f32,
    pub steps: Vec<EulerStep>,
}

fn shift_sigma(shift: f32, time: f32) -> f32 {
    shift * time / (1.0 + (shift - 1.0) * time)
}

/// The normal scheduler interpolates network time between the shifted table endpoints,
/// then invokes the model's sigma function again. A naive linear sigma ramp is different.
fn normal(index: u16, count: u16, shift: f32) -> f32 {
    let end = shift_sigma(shift, 0.001) * 1000.0;
    let step = (end - 1000.0) / f32::from(count - 1);
    let time = if index < count / 2 {
        f32::from(index).mul_add(step, 1000.0)
    } else {
        f32::from(count - 1 - index).mul_add(-step, end)
    };
    shift_sigma(shift, time / 1000.0)
}
fn simple(index: u16, count: u16, shift: f32) -> f32 {
    let slot = 1000 - (index * 1000 / count);
    let time = f32::from(slot) / 1000.0 * 1000.0;
    shift_sigma(shift, time / 1000.0)
}
impl Schedule {
    /// # Errors
    /// The input seed must fit the qualified nonnegative signed 32-bit range.
    pub fn new(stage: Stage, variant: Variant, seed: u32) -> Result<Self> {
        ensure!(i32::try_from(seed).is_ok(), "Seed out of range");
        let (count, shift, override_start, rescale) = match stage {
            Stage::Structure => (12, 5.0, Some(0.667), 0.7),
            Stage::Shape512 | Stage::Shape1024 if variant == Variant::Stock => {
                (12, 3.0, Some(0.769), 0.5)
            }
            Stage::Shape512 | Stage::Shape1024 => (4, 3.0, None, 0.0),
            Stage::Texture => (12, 3.0, None, 0.0),
        };
        // CFGOverride captures the original model's shift (3) before the structure
        // patch installs a separate shift (5). It compares against actual sigma.
        let guided_until = override_start.map(|percent| shift_sigma(3.0, 1.0 - percent));
        let is_simple = stage == Stage::Shape1024;
        let sigma = |index| {
            if index == count {
                0.0
            } else if is_simple {
                simple(index, count, shift)
            } else {
                normal(index, count, shift)
            }
        };
        let steps = (0..count)
            .map(|index| {
                let current = sigma(index);
                EulerStep {
                    sigma: current,
                    next_sigma: sigma(index + 1),
                    timestep: current * 1000.0,
                    guidance: if guided_until.is_some_and(|cutoff| current > cutoff) {
                        7.5
                    } else {
                        1.0
                    },
                }
            })
            .collect();
        Ok(Self {
            stage,
            variant,
            seed: seed + u32::from(stage == Stage::Texture),
            scheduler: if is_simple { "simple" } else { "normal" }.into(),
            shift,
            rescale,
            steps,
        })
    }

    /// # Errors
    /// Rejects unsupported seeds. All stages are returned in execution order.
    pub fn cascade(variant: Variant, seed: u32) -> Result<Vec<Self>> {
        [
            Stage::Structure,
            Stage::Shape512,
            Stage::Shape1024,
            Stage::Texture,
        ]
        .into_iter()
        .map(|stage| Self::new(stage, variant, seed))
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn turbo_only_distills_the_two_shape_passes() -> Result<()> {
        for (variant, shape_steps) in [(Variant::Turbo, 4), (Variant::Stock, 12)] {
            let stages = Schedule::cascade(variant, 42)?;
            let structure = &stages[0];
            assert_eq!(structure.steps.len(), 12);
            assert_eq!(
                structure.steps.iter().filter(|s| s.guidance > 1.0).count(),
                9
            );
            assert!((structure.steps[11].sigma - 0.024_414_063).abs() < 2e-7);
            assert_eq!(stages[1].steps.len(), shape_steps);
            assert_eq!(stages[2].steps.len(), shape_steps);
            assert_eq!(stages[1].scheduler, "normal");
            assert_eq!(stages[2].scheduler, "simple");
            assert_eq!(stages[3].seed, 43);
            assert_eq!(stages[3].steps.len(), 12);
            for plan in stages {
                assert!(
                    plan.steps
                        .iter()
                        .all(|s| s.sigma > s.next_sigma && s.next_sigma >= 0.0)
                );
                assert!((plan.steps[0].sigma - 1.0).abs() < 1e-7);
                assert!(plan.steps.last().unwrap().next_sigma.abs() < 1e-7);
            }
        }
        let _ = Schedule::cascade(Variant::Turbo, u32::MAX).expect_err("texture seed overflow");
        Ok(())
    }

    #[cfg(feature = "native-encoder")]
    #[test]
    fn compares_against_libtorch_discrete_flow_and_linspace() -> Result<()> {
        use tch::Device;
        use tch::Kind;
        use tch::Tensor;
        for plan in Schedule::cascade(Variant::Turbo, 0)?
            .into_iter()
            .chain(Schedule::cascade(Variant::Stock, 0)?)
        {
            let options = (Kind::Float, Device::Cpu);
            let shift = f64::from(plan.shift);
            let transform = |time: &Tensor| -> Result<Tensor> {
                let t = time.f_div_scalar(1000.0)?;
                Ok(t.f_mul_scalar(shift)?
                    .f_div(&t.f_mul_scalar(shift - 1.0)?.f_add_scalar(1.0)?)?)
            };
            let ticks = Tensor::f_arange_start(1, 1001, options)?
                .f_div_scalar(1000.0)?
                .f_mul_scalar(1000.0)?;
            let table = transform(&ticks)?;
            let n = i64::try_from(plan.steps.len())?;
            let hi = table.f_select(0, 999)?.f_mul_scalar(1000.0)?;
            let lo = table.f_select(0, 0)?.f_mul_scalar(1000.0)?;
            let schedule = transform(&Tensor::f_linspace_tensor_tensor(&hi, &lo, n, options)?)?;
            for (i, step) in plan.steps.iter().enumerate() {
                let i = i64::try_from(i)?;
                let expected = if plan.scheduler == "simple" {
                    table.f_double_value(&[999 - i * 1000 / n])?
                } else {
                    schedule.f_double_value(&[i])?
                };
                assert!(
                    (f64::from(step.sigma) - expected).abs() < 2e-7,
                    "{plan:?} step {i} expected {expected}"
                );
            }
        }
        Ok(())
    }
}
