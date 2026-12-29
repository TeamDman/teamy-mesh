use crate::cli::output::CliOutput;
use crate::sdk::Client;
use crate::sdk::Exporter;
use crate::sdk::GpuAdmission;
use crate::sdk::NativeStage;
use crate::sdk::Variant;
use arbitrary::Arbitrary;
use eyre::Result;
use eyre::ensure;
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
    /// Inspect one native Turbo CUDA pass or pipeline instead of a reference variant and exporter.
    #[facet(args::named)]
    pub native_stage: Option<NativeStage>,
    /// Isolated Hybrid export from pinned synthetic decoder outputs. No inference or model loads.
    #[facet(args::named, default)]
    pub reference_export: bool,
}
impl ModelAdmissionArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        if self.reference_export {
            ensure!(
                self.native_stage.is_none() && self.variant.is_none() && self.exporter.is_none(),
                "Use --reference-export alone for the pinned synthetic replay"
            );
            return Ok(CliOutput::facet(
                Client::local()?.reference_export_admission(cancel)?,
            ));
        }
        if let Some(stage) = self.native_stage {
            ensure!(
                self.variant.is_none() && self.exporter.is_none(),
                "Use --native-stage alone. Each native GPU pass is Turbo with the Rust exporter"
            );
            return Ok(CliOutput::facet(
                Client::local()?.native_admission(stage, cancel)?,
            ));
        }
        Ok(CliOutput::facet(GpuAdmission::inspect(
            self.variant.unwrap_or_default(),
            self.exporter.unwrap_or_default(),
            cancel,
        )?))
    }
}
