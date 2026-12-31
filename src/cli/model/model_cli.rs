use super::model_command::ModelCommand;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Inspect local models and run optional native inference stages.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct ModelArgs {
    #[facet(args::subcommand)]
    pub command: ModelCommand,
}
impl ModelArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> eyre::Result<CliOutput> {
        #[cfg(windows)]
        if matches!(
            &self.command,
            ModelCommand::KandinskyCheck(_)
                | ModelCommand::KandinskyRender(_)
                | ModelCommand::KandinskyBake(_)
                | ModelCommand::KandinskyUnwrap(_)
                | ModelCommand::KandinskyTexture(_)
                | ModelCommand::KandinskyEncode(_)
                | ModelCommand::KandinskySample(_)
                | ModelCommand::KandinskyDecode(_)
                | ModelCommand::KandinskyAnchors(_)
                | ModelCommand::KandinskyFinish(_)
                | ModelCommand::Assemble(_)
                | ModelCommand::Bake(_)
                | ModelCommand::CompareBake(_)
                | ModelCommand::CompareContour(_)
                | ModelCommand::CudaSession(_)
                | ModelCommand::Decode(_)
                | ModelCommand::Encode(_)
                | ModelCommand::Sample(_)
                | ModelCommand::Structure(_)
        ) {
            return guarded(cancel, || self.dispatch(cancel));
        }
        self.dispatch(cancel)
    }

    fn dispatch(self, cancel: &CancellationScope) -> eyre::Result<CliOutput> {
        match self.command {
            ModelCommand::KandinskyTexture(args) => args.invoke(cancel),
            ModelCommand::KandinskyRender(args) => args.invoke(cancel),
            ModelCommand::KandinskyBake(args) => args.invoke(cancel),
            ModelCommand::KandinskyUnwrap(args) => args.invoke(cancel),
            ModelCommand::KandinskyDecode(args) => args.invoke(cancel),
            ModelCommand::KandinskyAnchors(args) => args.invoke(cancel),
            ModelCommand::KandinskyFinish(args) => args.invoke(cancel),
            ModelCommand::KandinskySample(args) => args.invoke(cancel),
            ModelCommand::KandinskyEncode(args) => args.invoke(cancel),
            ModelCommand::KandinskyCapacity(args) => args.invoke(cancel),
            ModelCommand::Profiles(args) => args.invoke(cancel),
            ModelCommand::KandinskyPrepare(args) => args.invoke(cancel),
            ModelCommand::KandinskyCheck(args) => args.invoke(cancel),
            ModelCommand::Admission(args) => args.invoke(cancel),
            ModelCommand::Assemble(args) => args.invoke(cancel),
            ModelCommand::Bake(args) => args.invoke(cancel),
            ModelCommand::Compare(args) => args.invoke(cancel),
            ModelCommand::CompareBake(args) => args.invoke(cancel),
            ModelCommand::CompareContour(args) => args.invoke(cancel),
            ModelCommand::CompareFlow(args) => args.invoke(cancel),
            ModelCommand::CompareTrace(args) => args.invoke(cancel),
            ModelCommand::CudaSession(args) => args.invoke(cancel),
            ModelCommand::Decode(args) => args.invoke(cancel),
            ModelCommand::Encode(args) => args.invoke(cancel),
            ModelCommand::Reserve(args) => args.invoke(cancel),
            ModelCommand::Sample(args) => args.invoke(cancel),
            ModelCommand::Schedule(args) => args.invoke(cancel),
            ModelCommand::Structure(args) => args.invoke(cancel),
            ModelCommand::Inspect(args) => args.invoke(cancel),
            ModelCommand::Trace(args) => args.invoke(cancel),
        }
    }
}

#[cfg(windows)]
fn guarded(
    cancel: &CancellationScope,
    run: impl FnOnce() -> eyre::Result<CliOutput>,
) -> eyre::Result<CliOutput> {
    use crate::reference::game_check;
    use std::sync::mpsc::RecvTimeoutError;
    use std::sync::mpsc::sync_channel;
    use std::thread;
    use std::time::Duration;

    cancel.bail_if_cancelled()?;
    game_check()?;
    thread::scope(|scope| {
        let (stop, rx) = sync_channel::<()>(0);
        scope.spawn(move || {
            while let Err(RecvTimeoutError::Timeout) = rx.recv_timeout(Duration::from_secs(1)) {
                if cancel.is_cancelled() {
                    break;
                }
                if let Err(error) = game_check() {
                    tracing::warn!(%error, "Deferring CPU stage during game activity");
                    cancel.request_cancel("Game activity detected during native execution");
                    break;
                }
            }
        });
        let result = run();
        drop(stop);
        result
    })
}
