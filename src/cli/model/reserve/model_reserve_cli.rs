use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Publish one coordinator's aggregate of pending GPU allocations for this profile.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelReserveArgs {
    /// Additional MiB not yet reflected in free memory. Set to zero to clear.
    #[facet(args::named)]
    pub mib: u32,
    /// Lifetime in seconds (default 60, maximum 3600).
    #[facet(args::named)]
    pub seconds: Option<u32>,
}
impl ModelReserveArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        Ok(CliOutput::facet(Client::local()?.reserve_gpu(
            self.mib,
            self.seconds.unwrap_or(60),
            cancel,
        )?))
    }
}
