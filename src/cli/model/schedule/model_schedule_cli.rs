use crate::cli::output::CliOutput;
use crate::model::Schedule;
use crate::sdk::Variant;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Inspect structure, both shape passes and texture timesteps without loading a model.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelScheduleArgs {
    /// One of turbo (default) or stock.
    #[facet(args::named)]
    pub variant: Option<Variant>,
    /// Base seed. Texture uses the next seed.
    #[facet(args::named)]
    pub seed: Option<u32>,
}
impl ModelScheduleArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        Ok(CliOutput::facet(Schedule::cascade(
            self.variant.unwrap_or_default(),
            self.seed.unwrap_or(42),
        )?))
    }
}
