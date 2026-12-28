use super::worker_command::WorkerCommand;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;
/// Control a single local worker. No system service is installed.
#[derive(Debug, Facet, Arbitrary, PartialEq)]
pub struct WorkerArgs {
    #[facet(args::subcommand)]
    pub command: WorkerCommand,
}
impl WorkerArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> eyre::Result<CliOutput> {
        match self.command {
            WorkerCommand::Start(args) => args.invoke(cancel),
            WorkerCommand::Serve(args) => args.invoke(cancel),
            WorkerCommand::Status(args) => args.invoke(cancel),
            WorkerCommand::Stop(args) => args.invoke(cancel),
        }
    }
}
