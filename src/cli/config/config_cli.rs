use super::config_command::ConfigCommand;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;
/// Select an existing local rootless machine and cached files.
#[derive(Debug, Facet, Arbitrary, PartialEq)]
pub struct ConfigArgs {
    #[facet(args::subcommand)]
    pub command: ConfigCommand,
}
impl ConfigArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> eyre::Result<CliOutput> {
        match self.command {
            ConfigCommand::Show(args) => args.invoke(cancel),
            ConfigCommand::Validate(args) => args.invoke(cancel),
            ConfigCommand::Set(args) => args.invoke(cancel),
            ConfigCommand::Clear(args) => args.invoke(cancel),
        }
    }
}
