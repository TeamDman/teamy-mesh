use crate::cli::output::CliOutput;
use crate::sdk::TraceComparison;
use crate::sdk::TraceConditionComparison;
use crate::sdk::TraceStepComparison;
use arbitrary::Arbitrary;
use eyre::Result;
use eyre::bail;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Compare the eight instrumented production tensors to a native caddy
/// trajectory. Uses saved files only. No pass threshold is implied.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelCompareTraceArgs {
    /// Capture directory containing trace.json and its payloads.
    #[facet(args::named)]
    pub reference: String,
    /// Native worker's retained probes directory.
    #[facet(args::named)]
    pub probes: Option<String>,
    /// A single terminal checkpoint with the exact captured reference inputs.
    #[facet(args::named)]
    pub checkpoint: Option<String>,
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
                    "Choose exactly one of --probes, --checkpoint, --occupancy or --conditioning"
                );
            }
        }
    }
}
