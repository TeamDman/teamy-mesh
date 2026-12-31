use super::job_command::JobCommand;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;
/// Submit and inspect jobs owned by this user profile.
#[derive(Debug, Facet, Arbitrary, PartialEq)]
pub struct JobArgs {
    #[facet(args::subcommand)]
    pub command: JobCommand,
}
impl JobArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> eyre::Result<CliOutput> {
        match self.command {
            JobCommand::Submit(args) => args.invoke(cancel),
            JobCommand::List(args) => args.invoke(cancel),
            JobCommand::Status(args) => args.invoke(cancel),
            JobCommand::Progress(args) => args.invoke(cancel),
            JobCommand::Cancel(args) => args.invoke(cancel),
            JobCommand::Result(args) => args.invoke(cancel),
            JobCommand::Export(args) => args.invoke(cancel),
            JobCommand::Retry(args) => args.invoke(cancel),
            JobCommand::Texture(args) => args.invoke(cancel),
        }
    }
}
