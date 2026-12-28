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

/// Show the selected window without activating it.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct WindowShowArgs {
    /// Explicit ID returned by window list.
    #[facet(args::named)]
    pub id: String,
    /// Optional revision check.
    #[facet(args::named)]
    pub revision: Option<u64>,
}
impl WindowShowArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        let windows = Windows::new(&client);
        let request = Request {
            window: self.id,
            revision: self.revision,
            operation: Operation::Show,
        };
        Ok(CliOutput::facet(windows.send(&request, None, cancel)?))
    }
}
