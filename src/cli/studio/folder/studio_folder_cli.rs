use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

/// Select the output parent or reset to internal storage.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioFolderArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// Parent folder. Omit to reset.
    #[facet(args::named)]
    pub output: Option<String>,
}
impl StudioFolderArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        self.target.invoke(
            &client,
            if let Some(path) = self.output {
                Action::Folder(absolute(path)?)
            } else {
                Action::ClearFolder
            },
            cancel,
        )
    }
}
