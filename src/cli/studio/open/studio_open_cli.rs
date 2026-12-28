use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use crate::studio::Resource;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Open a resource by identity. Reuse its tab unless duplicate is selected.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioOpenArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// Use the synthetic caddy example from the local reference cache.
    #[facet(args::named, default)]
    pub demo: bool,
    /// Transparent PNG source.
    #[facet(args::named)]
    pub image: Option<String>,
    /// Selected GLB asset.
    #[facet(args::named)]
    pub glb: Option<String>,
    /// Local 32³ or 64³ occupancy mask to inspect on the Volume page.
    #[facet(args::named)]
    pub volume: Option<String>,
    /// Open a distinct copy of the tab.
    #[facet(args::named, default)]
    pub duplicate: bool,
}
impl StudioOpenArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        if self.demo {
            eyre::ensure!(
                self.image.is_none()
                    && self.glb.is_none()
                    && self.volume.is_none()
                    && !self.duplicate,
                "Use --demo without file or duplicate options"
            );
            return self.target.invoke(&client, Action::Demo, cancel);
        }
        self.target.invoke(
            &client,
            {
                eyre::ensure!(
                    self.image.is_some() || self.glb.is_some() || self.volume.is_some(),
                    "Choose at least one file"
                );
                let resource = Resource::files(
                    self.image.map(Into::into),
                    self.glb.map(Into::into),
                    self.volume.map(Into::into),
                )?;
                if self.duplicate {
                    Action::Duplicate(resource)
                } else {
                    Action::Open(resource)
                }
            },
            cancel,
        )
    }
}
