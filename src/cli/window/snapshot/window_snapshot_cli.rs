use crate::cli::output::CliOutput;
use crate::sdk::Client;
use crate::window::Operation;
use crate::window::Request;
use crate::window::Windows;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Read the selected window state.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct WindowSnapshotArgs {
    /// Explicit ID returned by window list.
    #[facet(args::named)]
    pub id: String,
    /// Optional revision check.
    #[facet(args::named)]
    pub revision: Option<u64>,
}
impl WindowSnapshotArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        let windows = Windows::new(&client);
        let request = Request {
            window: self.id,
            revision: self.revision,
            operation: Operation::Snapshot,
        };
        Ok(CliOutput::facet(windows.send(&request, None, cancel)?))
    }
}
