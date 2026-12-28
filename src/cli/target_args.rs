use crate::cli::output::CliOutput;
use crate::sdk::Client;
use crate::studio::Action;
use crate::studio::Studio;
use crate::window::Operation;
use crate::window::Request;
use crate::window::Windows;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Select a saved or live studio session.
#[derive(Facet, Arbitrary, Debug, PartialEq, Default)]
#[facet(rename_all = "kebab-case")]
pub struct TargetArgs {
    /// Explicit live window ID. Omit for the saved studio session.
    #[facet(args::named)]
    pub window: Option<String>,
    /// Reject a stale session revision.
    #[facet(args::named)]
    pub revision: Option<u64>,
}
impl TargetArgs {
    pub(crate) fn state(&self, client: &Client) -> Result<Studio> {
        if let Some(id) = &self.window {
            Ok(Windows::new(client).snapshot(id)?.state.studio)
        } else {
            client.saved_studio()
        }
    }
    pub(crate) fn invoke(
        self,
        client: &Client,
        action: Action,
        cancel: &CancellationScope,
    ) -> Result<CliOutput> {
        let snapshot = if let Some(id) = self.window {
            Windows::new(client)
                .send(
                    &Request {
                        window: id,
                        revision: self.revision,
                        operation: Operation::Edit(action),
                    },
                    None,
                    cancel,
                )?
                .state
        } else {
            client.edit_studio(action, self.revision, cancel)?
        };
        Ok(CliOutput::facet(snapshot))
    }
    pub(crate) fn modify(
        mut self,
        client: &Client,
        f: impl FnOnce(&Studio) -> Result<Action>,
        cancel: &CancellationScope,
    ) -> Result<CliOutput> {
        let studio = self.state(client)?;
        let action = f(&studio)?;
        self.revision.get_or_insert(studio.revision);
        self.invoke(client, action, cancel)
    }
}
