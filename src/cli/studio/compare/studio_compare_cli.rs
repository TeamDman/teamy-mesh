use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use crate::studio::Compare;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

/// Choose a second model, move the shared-camera divider or clear the comparison.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioCompareArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// Right-hand GLB file.
    #[facet(args::named)]
    pub glb: Option<String>,
    /// ID of a tab with a finished GLB.
    #[facet(args::named)]
    pub tab: Option<String>,
    /// ID of a job with a retained model.
    #[facet(args::named)]
    pub job: Option<String>,
    /// Current model's share from 0 to 100. Defaults to 50 on first use.
    #[facet(args::named)]
    pub split: Option<u8>,
    /// Remove the comparison and return to the primary viewport.
    #[facet(args::named, default)]
    pub clear: bool,
}
impl StudioCompareArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let request = Compare {
            glb: self.glb.map(absolute).transpose()?,
            tab: self.tab,
            job: self.job.map(|s| s.parse()).transpose()?,
            split: self.split,
            clear: self.clear,
        };
        self.target
            .invoke(&Client::local()?, Action::Compare(request), cancel)
    }
}
