use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;

#[derive(Facet, Debug)]
struct CacheShowReport {
    path: String,
}

/// Show the cache path.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct CacheShowArgs;

impl CacheShowArgs {
    /// # Errors
    ///
    /// Reports invalid or missing cache configuration.
    pub fn invoke(self) -> Result<CliOutput> {
        Ok(CliOutput::facet(CacheShowReport {
            path: Client::local()?
                .configuration()?
                .weights
                .display()
                .to_string(),
        }))
    }
}
