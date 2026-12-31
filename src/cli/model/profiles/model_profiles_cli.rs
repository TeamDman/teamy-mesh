use crate::cli::output::CliOutput;
use crate::sdk::ModelProfile;
use crate::sdk::ProfileInfo;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Discover model families and supported operations without starting a worker.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct ModelProfilesArgs {
    /// Limit the catalog to one model family.
    #[facet(args::named)]
    pub profile: Option<ModelProfile>,
}
impl ModelProfilesArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let mut rows = ProfileInfo::all();
        rows.retain(|r| self.profile.is_none_or(|wanted| r.profile == wanted));
        Ok(CliOutput::facet(rows))
    }
}
