use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use arbitrary::Arbitrary;
use eyre::Result;
use eyre::bail;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Inspect two intersecting faces from inspect --overlaps or clear the pair.
/// The live window snapshot includes the original corners and crossing segment.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioPairArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// First zero-based GLB face ID.
    #[facet(args::named)]
    pub first: Option<usize>,
    /// Second zero-based GLB face ID.
    #[facet(args::named)]
    pub second: Option<usize>,
    /// Remove the selected pair without closing the audit.
    #[facet(args::named, default)]
    pub clear: bool,
}
impl StudioPairArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let action = match (self.first, self.second, self.clear) {
            (Some(a), Some(b), false) if a != b => Action::Pair([a, b]),
            (None, None, true) => Action::ClearPair,
            _ => {
                bail!("Choose --first and --second with distinct face IDs, or --clear");
            }
        };
        self.target.invoke(&Client::local()?, action, cancel)
    }
}
