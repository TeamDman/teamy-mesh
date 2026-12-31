use super::studio_command::StudioCommand;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;
/// Edit the saved studio without a GUI, or target an existing window by ID.
#[derive(Debug, Facet, Arbitrary, PartialEq)]
pub struct StudioArgs {
    #[facet(args::subcommand)]
    pub command: StudioCommand,
}
impl StudioArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> eyre::Result<CliOutput> {
        match self.command {
            StudioCommand::Admission(args) => args.invoke(cancel),
            StudioCommand::New(args) => args.invoke(cancel),
            StudioCommand::Open(args) => args.invoke(cancel),
            StudioCommand::Select(args) => args.invoke(cancel),
            StudioCommand::CloseTab(args) => args.invoke(cancel),
            StudioCommand::Navigate(args) => args.invoke(cancel),
            StudioCommand::Back(args) => args.invoke(cancel),
            StudioCommand::Forward(args) => args.invoke(cancel),
            StudioCommand::View(args) => args.invoke(cancel),
            StudioCommand::Pair(args) => args.invoke(cancel),
            StudioCommand::Compare(args) => args.invoke(cancel),
            StudioCommand::Config(args) => args.invoke(cancel),
            StudioCommand::Controls(args) => args.invoke(cancel),
            StudioCommand::Settings(args) => args.invoke(cancel),
            StudioCommand::Cutout(args) => args.invoke(cancel),
            StudioCommand::Image(args) => args.invoke(cancel),
            StudioCommand::Folder(args) => args.invoke(cancel),
            StudioCommand::Job(args) => args.invoke(cancel),
            StudioCommand::Prepare(args) => args.invoke(cancel),
            StudioCommand::Generate(args) => args.invoke(cancel),
            StudioCommand::Export(args) => args.invoke(cancel),
            StudioCommand::Refresh(args) => args.invoke(cancel),
        }
    }
}
