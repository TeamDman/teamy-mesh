use super::window_command::WindowCommand;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;
/// Control one explicitly selected live window.
#[derive(Debug, Facet, Arbitrary, PartialEq)]
pub struct WindowArgs {
    #[facet(args::subcommand)]
    pub command: WindowCommand,
}
impl WindowArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> eyre::Result<CliOutput> {
        match self.command {
            WindowCommand::List(args) => args.invoke(cancel),
            WindowCommand::Open(args) => args.invoke(cancel),
            WindowCommand::Show(args) => args.invoke(cancel),
            WindowCommand::Hide(args) => args.invoke(cancel),
            WindowCommand::Snapshot(args) => args.invoke(cancel),
            WindowCommand::Close(args) => args.invoke(cancel),
            WindowCommand::Capture(args) => args.invoke(cancel),
            WindowCommand::Resize(args) => args.invoke(cancel),
        }
    }
}
