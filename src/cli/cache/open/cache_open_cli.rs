use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Context;
use eyre::Result;
use facet::Facet;

/// Open the cache path in the platform file manager.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct CacheOpenArgs;

impl CacheOpenArgs {
    /// # Errors
    ///
    /// Returns an error if the selected weights folder is unavailable
    /// or the file manager cannot be launched.
    pub fn invoke(self) -> Result<CliOutput> {
        let folder = Client::local()?.configuration()?.weights;
        eyre::ensure!(folder.is_dir(), "The configured weights folder is missing");
        open::that_detached(&folder)
            .wrap_err_with(|| format!("Failed to open {} in file manager", folder.display()))?;
        Ok(CliOutput::none())
    }
}
