use crate::cli::output::CliOutput;
use crate::model::Stage;
use crate::sdk::StepReplay;
use crate::sdk::TraceComparison;
use crate::sdk::TraceConditionComparison;
use crate::sdk::TraceStepComparison;
use arbitrary::Arbitrary;
use eyre::Result;
use eyre::bail;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Compare the eight instrumented production tensors to a native caddy
/// trajectory. Uses saved files only. No pass threshold is implied.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelCompareTraceArgs {
    /// Capture directory containing trace.json and its payloads.
    #[facet(args::named)]
    pub reference: String,
    /// Check the initial Gaussian draw for shape1024 or texture.
    /// Run the native binary with CUDA hidden. Seeds the process CPU generator.
    #[facet(args::named)]
    pub noise: Option<Stage>,
    /// Use the explicitly fused CPU transform for --noise.
    #[facet(args::named, default)]
    pub fused: bool,
    /// Replay captured Euler arithmetic for shape1024 or texture.
    #[facet(args::named)]
    pub updates: Option<Stage>,
    /// With --updates, include every native step in this directory.
    #[facet(args::named)]
    pub native_steps: Option<String>,
    /// Native worker's retained probes directory.
    #[facet(args::named)]
    pub probes: Option<String>,
    /// A single terminal checkpoint with the exact captured reference inputs.
    #[facet(args::named)]
    pub checkpoint: Option<String>,
    /// With a texture --checkpoint, compare its actual native fine-shape parent too.
    #[facet(args::named)]
    pub shape_checkpoint: Option<String>,
    /// Compare the occupied cells of a 32 or 64 grid to the capture.
    #[facet(args::named)]
    pub occupancy: Option<String>,
    /// Compare stored `DINOv3` features in f32 and after rounding both to bf16.
    #[facet(args::named)]
    pub conditioning: Option<String>,
}
impl ModelCompareTraceArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let reference = self.reference.as_ref();
        if self.fused && self.noise.is_none() {
            bail!("Use --fused with --noise only");
        }
        if let Some(stage) = self.noise {
            if self.updates.is_some()
                || self.native_steps.is_some()
                || self.shape_checkpoint.is_some()
                || self.probes.is_some()
                || self.conditioning.is_some()
                || self.checkpoint.is_some()
                || self.occupancy.is_some()
            {
                bail!("Choose only --noise and --reference");
            }
            #[cfg(feature = "native-encoder")]
            return Ok(CliOutput::facet(StepReplay::initial_noise(
                reference, stage, self.fused, cancel,
            )?));
            #[cfg(not(feature = "native-encoder"))]
            bail!("Use the native binary with CUDA hidden for the {stage:?} CPU draw");
        }
        if let Some(stage) = self.updates {
            if self.probes.is_some()
                || self.checkpoint.is_some()
                || self.occupancy.is_some()
                || self.conditioning.is_some()
            {
                bail!(
                    "Use --updates with only --reference and optional --native-steps or --shape-checkpoint"
                );
            }
            return Ok(CliOutput::facet(StepReplay::measure(
                reference,
                stage,
                self.native_steps.as_deref().map(Path::new),
                self.shape_checkpoint.as_deref().map(Path::new),
                cancel,
            )?));
        }
        if self.native_steps.is_some() {
            bail!("Supply --native-steps with --updates");
        }
        if let Some(shape) = &self.shape_checkpoint {
            let (None, Some(texture), None, None) = (
                &self.probes,
                &self.checkpoint,
                &self.occupancy,
                &self.conditioning,
            ) else {
                bail!("Supply --shape-checkpoint only with --checkpoint");
            };
            return Ok(CliOutput::facet(TraceStepComparison::measure_chain(
                reference,
                texture.as_ref(),
                shape.as_ref(),
                cancel,
            )?));
        }
        match (
            self.probes,
            self.checkpoint,
            self.occupancy,
            self.conditioning,
        ) {
            (None, None, None, Some(file)) => Ok(CliOutput::facet(
                TraceConditionComparison::measure(reference, file.as_ref(), cancel)?,
            )),
            (Some(root), None, None, None) => Ok(CliOutput::facet(TraceComparison::measure(
                reference,
                root.as_ref(),
                cancel,
            )?)),
            (None, Some(file), None, None) => Ok(CliOutput::facet(TraceStepComparison::measure(
                reference,
                file.as_ref(),
                cancel,
            )?)),
            (None, None, Some(file), None) => Ok(CliOutput::facet(TraceStepComparison::grid(
                reference,
                file.as_ref(),
                cancel,
            )?)),
            _ => {
                bail!(
                    "Choose exactly one of --probes, --checkpoint, --occupancy, --conditioning, --updates or --noise"
                );
            }
        }
    }
}
