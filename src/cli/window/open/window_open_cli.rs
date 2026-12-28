use crate::cli::launch_args::LaunchArgs;
use crate::cli::output::CliOutput;
use crate::sdk::Client;
use crate::window::Windows;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use std::env;
use teamy_cancellation::CancellationScope;

/// Launch a detached studio window. Use --headless for focus-free software rendering.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct WindowOpenArgs {
    /// Startup options.
    #[facet(flatten, default)]
    pub options: LaunchArgs,
}
impl WindowOpenArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        let launch = self.options.launch(true)?;
        Ok(CliOutput::facet(Windows::new(&client).open(
            &env::current_exe()?,
            &launch,
            cancel,
        )?))
    }
}
