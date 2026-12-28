use crate::cli::launch_args::LaunchArgs;
use crate::cli::output::CliOutput;
#[cfg(feature = "desktop")]
use crate::desktop;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Open the native Mesh studio, or serve a virtual window with --headless.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct GuiArgs {
    /// Startup options.
    #[facet(flatten, default)]
    pub options: LaunchArgs,
    /// Keep this session independent of the saved studio.
    #[facet(args::named, default)]
    pub isolated: bool,
}
impl GuiArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        let launch = self.options.launch(self.isolated)?;
        #[cfg(feature = "desktop")]
        {
            desktop::run(launch, cancel)?;
            Ok(CliOutput::none())
        }
        #[cfg(not(feature = "desktop"))]
        {
            drop(launch);
            cancel.bail_if_cancelled()?;
            eyre::bail!("Rebuild with the desktop feature");
        }
    }
}
