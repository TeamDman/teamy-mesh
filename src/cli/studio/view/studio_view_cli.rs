use crate::cli::camera_args::CameraArgs;
use crate::cli::output::CliOutput;
use crate::cli::target_args::TargetArgs;
use crate::sdk::Client;
use crate::studio::Action;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Orbit, zoom, pan or change shading.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct StudioViewArgs {
    /// Target and revision.
    #[facet(flatten, default)]
    pub target: TargetArgs,
    /// Camera settings.
    #[facet(flatten, default)]
    pub view: CameraArgs,
}
impl StudioViewArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        self.target.modify(
            &client,
            |s| Ok(Action::Camera(self.view.update(s.current().camera)?)),
            cancel,
        )
    }
}
