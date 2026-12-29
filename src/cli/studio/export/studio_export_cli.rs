use crate::asset::ExportPart;
use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use crate::studio::ExportTarget;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

/// Export the active GLB or a PNG material map.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioExportArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// New file.
    #[facet(args::named)]
    pub output: String,
    /// Model (default), indexed, base-color or metallic-roughness.
    /// Indexed only merges byte-identical native corners. It preserves UV seams.
    #[facet(args::named)]
    pub part: Option<ExportPart>,
}
impl StudioExportArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        self.target.invoke(
            &client,
            Action::Export(ExportTarget {
                output: absolute(self.output)?,
                part: self.part.unwrap_or_default(),
            }),
            cancel,
        )
    }
}
