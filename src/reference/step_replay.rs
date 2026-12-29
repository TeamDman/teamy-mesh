//! Isolate each arithmetic operation between the sparse flow calls. Each
//! comparison starts with the recorded operands of that operation.
use super::native_run::read_controlled;
use super::native_run::read_step;
use super::request::CaptureMode;
use super::shape_input_comparison::ShapeInputComparison;
use super::trace_comparison::capture;
use super::trace_metrics::Moments;
use super::trace_metrics::TraceMetrics;
use super::trace_set::TraceSet;
use crate::model::EulerStep;
use crate::model::SampleCheckpoint;
use crate::model::Schedule;
use crate::model::Stage;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::array;
use std::path::Path;
use teamy_cancellation::CancellationScope;

const BYTES: usize = 32 * 13_469 * 4;

#[derive(Debug, Facet, PartialEq)]
pub struct StepReplay {
    pub reference_glb_sha256: String,
    pub stage: Stage,
    pub seed: u32,
    /// Present only if the supplied native trajectory used its own fine shape.
    pub shape_input: Option<ShapeInputComparison>,
    pub steps: Vec<StepAudit>,
}

#[derive(Debug, Facet, PartialEq)]
pub struct StepAudit {
    pub completed: usize,
    pub schedule: EulerStep,
    pub denoised: TraceMetrics,
    pub derivative: TraceMetrics,
    pub next_state: TraceMetrics,
    /// Counterfactual roundings are reported separately from the standard replay.
    pub fused_denoised: TraceMetrics,
    pub reciprocal_derivative: TraceMetrics,
    pub fused_next_state: TraceMetrics,
    pub native: Option<SampleCheckpoint>,
    pub native_next_state: Option<TraceMetrics>,
}

fn pair(data: &TraceSet, start: usize, index: usize, field: usize) -> &[u8] {
    let frame = data.bytes(start + 2 * (index / 4) + field / 2);
    let offset = BYTES * (2 * (index % 4) + field % 2);
    &frame[offset..offset + BYTES]
}
struct Operands<'a> {
    current: &'a [u8],
    velocity: &'a [u8],
    denoised: &'a [u8],
    derivative: &'a [u8],
    next: &'a [u8],
}

impl Operands<'_> {
    fn audit(
        &self,
        completed: usize,
        schedule: EulerStep,
        cancel: &CancellationScope,
    ) -> Result<StepAudit> {
        let sigma = schedule.sigma;
        let dt = schedule.next_sigma - sigma;
        ensure!(
            sigma > 0. && dt < 0. && (schedule.guidance - 1.).abs() < f32::EPSILON,
            "Expected unguided Euler sampling"
        );
        let fields = [
            self.current,
            self.velocity,
            self.denoised,
            self.derivative,
            self.next,
        ];
        let size = self.current.len();
        ensure!(
            size > 0 && size.is_multiple_of(4) && fields.iter().all(|v| v.len() == size),
            "Invalid update arrays"
        );
        let floats = fields.map(|v| v.as_chunks::<4>().0);
        let mut moments: [Moments; 6] = array::from_fn(|_| Moments::default());
        for i in 0..size / 4 {
            if i % 16384 == 0 {
                cancel.bail_if_cancelled()?;
            }
            let [x, v, denoised, d, next] = floats.map(|field| f32::from_le_bytes(field[i]));
            let residual = x - denoised;
            let trials = [
                (denoised, x - v * sigma),
                (d, residual / sigma),
                (next, x + d * dt),
                (denoised, (-v).mul_add(sigma, x)),
                (d, residual * sigma.recip()),
                (next, d.mul_add(dt, x)),
            ];
            for ((observed, calculated), stats) in trials.into_iter().zip(&mut moments) {
                ensure!(
                    observed.is_finite() && calculated.is_finite(),
                    "Nonfinite update at {completed}"
                );
                stats.sample(f64::from(observed), f64::from(calculated), [i, i]);
            }
        }
        let [
            denoised,
            derivative,
            next_state,
            fused_denoised,
            reciprocal_derivative,
            fused_next_state,
        ] = moments;
        Ok(StepAudit {
            completed,
            schedule,
            denoised: denoised.finish("denoised")?,
            derivative: derivative.finish("derivative")?,
            next_state: next_state.finish("next")?,
            fused_denoised: fused_denoised.finish("denoised-fma")?,
            reciprocal_derivative: reciprocal_derivative.finish("derivative-multiply")?,
            fused_next_state: fused_next_state.finish("next-fma")?,
            native: None,
            native_next_state: None,
        })
    }
}

impl StepReplay {
    /// Compare the worker's actual CPU Gaussian draw to the observed first
    /// sparse state. Run in an isolated process because this seeds `LibTorch`.
    ///
    /// # Errors
    /// Requires the native binary, CUDA hidden, a verified caddy update
    /// capture and a supported stage.
    #[cfg(feature = "native-encoder")]
    pub fn initial_noise(
        reference: &Path,
        stage: Stage,
        fused: bool,
        cancel: &CancellationScope,
    ) -> Result<TraceMetrics> {
        use crate::model::native::noise_bytes;
        ensure!(
            matches!(stage, Stage::Shape1024 | Stage::Texture),
            "Only high-resolution stages have first-state observations"
        );
        let (_, data) = capture(reference, cancel)?;
        ensure!(
            data.mode == CaptureMode::Steps,
            "Use a trace with --sparse-operators --step-inputs"
        );
        let seed = Schedule::new(stage, Variant::Turbo, 42)?.seed;
        let frame = if stage == Stage::Texture { 12 } else { 10 };
        let expected = pair(&data, frame, 0, 0);
        cancel.bail_if_cancelled()?;
        let native = noise_bytes(seed, 13_469, fused, cancel)?;
        TraceMetrics::dense(
            if fused {
                "initial-noise-fma"
            } else {
                "initial-noise"
            },
            expected,
            &native,
            cancel,
        )
    }

    /// Replay an instrumented Turbo caddy trajectory without a model or GPU.
    /// With a native directory, verify all adjacent descriptors and payloads.
    ///
    /// # Errors
    /// Rejects mismatched inputs, unsupported stages, nonfinite or incomplete
    /// captures, mixed native profiles and cancellation.
    pub fn measure(
        reference: &Path,
        stage: Stage,
        native: Option<&Path>,
        shape: Option<&Path>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            matches!(stage, Stage::Shape1024 | Stage::Texture),
            "Only shape1024 and texture have update observations"
        );
        ensure!(
            shape.is_none() || (stage == Stage::Texture && native.is_some()),
            "Only a native texture trajectory can accept a shape checkpoint"
        );
        let (reference_glb_sha256, data) = capture(reference, cancel)?;
        ensure!(
            data.mode == CaptureMode::Steps,
            "Use a caddy capture with --sparse-operators --step-inputs"
        );
        let schedule = Schedule::new(stage, Variant::Turbo, 42)?;
        let (first, last) = if stage == Stage::Texture {
            (12, 7)
        } else {
            (10, 6)
        };
        let mut shape_input = None;
        let mut parent = None;
        if let Some(path) = shape {
            let (record, bytes) = read_controlled(
                path,
                Stage::Shape1024,
                data.bytes(1),
                Some(data.bytes(5)),
                None,
                cancel,
            )?;
            shape_input = Some(ShapeInputComparison::compare(
                record,
                data.bytes(6),
                &bytes,
                cancel,
            )?);
            parent = Some(bytes);
        }
        let texture_parent =
            (stage == Stage::Texture).then(|| parent.as_deref().unwrap_or_else(|| data.bytes(6)));
        let mut steps: Vec<StepAudit> = Vec::with_capacity(schedule.steps.len());
        for (index, &step) in schedule.steps.iter().enumerate() {
            let completed = index + 1;
            let next = if completed == schedule.steps.len() {
                data.bytes(last)
            } else {
                pair(&data, first, completed, 0)
            };
            let operands = Operands {
                current: pair(&data, first, index, 0),
                velocity: pair(&data, first, index, 1),
                denoised: pair(&data, first, index, 2),
                derivative: pair(&data, first, index, 3),
                next,
            };
            let mut audit = operands.audit(completed, step, cancel)?;
            if let Some(root) = native {
                let path = root.join(format!("step-{completed:02}.json"));
                let (record, bytes) = read_step(
                    &path,
                    stage,
                    completed,
                    data.bytes(1),
                    Some(data.bytes(5)),
                    texture_parent,
                    cancel,
                )?;
                let previous = steps
                    .last()
                    .and_then(|s| s.native.as_ref())
                    .or_else(|| shape_input.as_ref().map(|p| &p.checkpoint));
                if let Some(peer) = previous {
                    ensure!(
                        peer.format == record.format
                            && peer.evaluation == record.evaluation
                            && peer.precision == record.precision
                            && peer.cuda == record.cuda,
                        "Mixed trajectory profiles at step {completed}"
                    );
                }
                audit.native = Some(record);
                audit.native_next_state =
                    Some(TraceMetrics::dense("native-next", next, &bytes, cancel)?);
            }
            steps.push(audit);
        }
        Ok(Self {
            reference_glb_sha256,
            stage,
            seed: schedule.seed,
            shape_input,
            steps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn replays_each_update_from_its_own_operands() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let x = 1f32.to_le_bytes();
            let v = 2f32.to_le_bytes();
            let denoised = 0f32.to_le_bytes();
            let wrong = 3f32.to_le_bytes();
            let next = 0.25f32.to_le_bytes();
            let step = EulerStep {
                sigma: 0.5,
                next_sigma: 0.25,
                timestep: 500.,
                guidance: 1.,
            };
            // Incorrect derivative, followed by an exact update from that derivative.
            let mut sample = Operands {
                current: &x,
                velocity: &v,
                denoised: &denoised,
                derivative: &wrong,
                next: &next,
            };
            let result = sample.audit(1, step, &scope)?;
            assert_eq!(result.denoised.equal_values, 1);
            assert_eq!(result.derivative.equal_values, 0);
            assert_eq!(result.next_state.equal_values, 1);
            let broken = f32::NAN.to_le_bytes();
            sample.next = &broken;
            let _ = sample.audit(1, step, &scope).expect_err("nonfinite");
            sample.next = &next;
            scope.request_cancel("test");
            let _ = sample.audit(1, step, &scope).expect_err("cancelled");
            Ok(())
        })
    }

    #[test]
    fn rejects_unknown_stages_and_unbound_shape_without_reading_a_capture() -> Result<()> {
        CancellationToken::new().with_scope(|scope| {
            let root = Path::new("absent");
            let _ = StepReplay::measure(root, Stage::Structure, None, None, &scope)
                .expect_err("bad stage");
            let _ = StepReplay::measure(root, Stage::Texture, None, Some(root), &scope)
                .expect_err("unbound texture");
            Ok(())
        })
    }
}
