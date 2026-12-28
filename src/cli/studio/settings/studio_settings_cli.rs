use crate::cli::output::CliOutput;
use crate::cli::settings_args::SettingsArgs;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Change generation settings on this tab.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioSettingsArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// Generation settings.
    #[facet(flatten, default)]
    pub settings: SettingsArgs,
}
impl StudioSettingsArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        let worker = client.worker_status()?;
        self.target.modify(
            &client,
            |s| {
                Ok(Action::Settings(self.settings.update(
                    if worker.running {
                        s.current().settings.for_backend(worker.backend)
                    } else {
                        s.current().settings
                    },
                )?))
            },
            cancel,
        )
    }
}
