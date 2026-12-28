use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use crate::studio::ConfigChange;
use arbitrary::Arbitrary;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use figue as args;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

/// Change one setting in the local profile shared by studio windows and the worker.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioConfigArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// Existing TRELLIS.2 weight folder.
    #[facet(args::named)]
    pub weights: Option<String>,
    /// Existing licensed encoder file.
    #[facet(args::named)]
    pub dino: Option<String>,
    /// Existing rootless Podman WSL connection.
    #[facet(args::named)]
    pub machine: Option<String>,
    /// Return to the default machine without changing weight paths.
    #[facet(args::named, default)]
    pub default_machine: bool,
    /// Restore discovered locations and machine.
    #[facet(args::named, default)]
    pub reset: bool,
    /// Check the four file sizes for this tab's selected variant.
    #[facet(args::named, default)]
    pub validate: bool,
}
impl StudioConfigArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let actions = [
            self.weights.is_some(),
            self.dino.is_some(),
            self.machine.is_some(),
            self.default_machine,
            self.reset,
            self.validate,
        ];
        ensure!(
            actions.into_iter().filter(|&selected| selected).count() == 1,
            "Choose exactly one setup operation"
        );
        let action = if let Some(path) = self.weights {
            ConfigChange::Weights(absolute(path)?)
        } else if let Some(path) = self.dino {
            ConfigChange::Dino(absolute(path)?)
        } else if self.reset {
            ConfigChange::Reset
        } else if self.validate {
            ConfigChange::Validate
        } else {
            ConfigChange::Machine(self.machine.unwrap_or_default())
        };
        self.target
            .invoke(&Client::local()?, Action::Configure(action), cancel)
    }
}
