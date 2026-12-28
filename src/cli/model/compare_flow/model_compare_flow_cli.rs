use crate::cli::output::CliOutput;
use crate::sdk::FlowComparison;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Inspect a saved synthetic CPU oracle and a native CPU or CUDA trajectory.
/// Numerical mismatches remain in the report. Check complete and passed.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelCompareFlowArgs {
    /// Reference stage directory with the ordered step-NN.bin packets.
    #[facet(args::named)]
    pub reference: String,
    /// Native stage directory with matching step-NN.json and .f32 files.
    #[facet(args::named)]
    pub native: String,
    /// Required for sparse stages. The original 32 or 64 occupancy grid.
    #[facet(args::named)]
    pub occupancy: Option<String>,
    /// Inspect only this many completed steps, starting with step one.
    #[facet(args::named)]
    pub through: Option<usize>,
}
impl ModelCompareFlowArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        Ok(CliOutput::facet(FlowComparison::measure(
            self.reference.as_ref(),
            self.native.as_ref(),
            self.occupancy.as_deref().map(Path::new),
            self.through,
            cancel,
        )?))
    }
}
