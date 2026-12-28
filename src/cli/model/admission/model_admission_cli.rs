use crate::cli::output::CliOutput;
use crate::sdk::Exporter;
use crate::sdk::GpuAdmission;
use crate::sdk::Variant;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Report GPU capacity and the measured cold-start budget without loading a model.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelAdmissionArgs {
    /// Either turbo (default) or stock.
    #[facet(args::named)]
    pub variant: Option<Variant>,
    /// One of hybrid (default), native or voyager.
    #[facet(args::named)]
    pub exporter: Option<Exporter>,
}
impl ModelAdmissionArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        Ok(CliOutput::facet(GpuAdmission::inspect(
            self.variant.unwrap_or_default(),
            self.exporter.unwrap_or_default(),
            cancel,
        )?))
    }
}
