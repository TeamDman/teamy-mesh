use crate::cli::output::CliOutput;
use crate::sdk::CaddyCapture;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Record the eight synthetic test tensors and the resulting GLB on an
/// idle profile. Requires the existing offline rootless GPU reference.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Figue exposes separate diagnostic switches for the established CLI"
)]
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelTraceArgs {
    /// Original synthetic tea caddy PNG. Any other file digest fails before startup.
    #[facet(args::named)]
    pub image: String,
    /// New directory under an existing local folder.
    #[facet(args::named)]
    pub output: String,
    /// Choose terminal, structure, sparse, steps, decoder-layers (digests),
    /// contour (signed grid and geometry), or decoders. The decoder
    /// option includes the raw mesh, guides and material rows (about 220 MiB).
    /// Use this instead of individual diagnostic flags.
    #[facet(args::named)]
    pub capture: Option<CaddyCapture>,
    /// With --capture contour, supply a qualified --capture decoders directory
    /// to run the isolated exporter only. No model weights are mounted.
    #[facet(args::named)]
    pub decoders: Option<String>,
    /// With --capture contour and --decoders, also observe the synthetic
    /// tetrahedral partition and graph cut. Exclude from timing comparisons.
    #[facet(args::named, default)]
    pub partition: bool,
    /// Additionally record sampled components from the synthetic structure model.
    #[facet(args::named, default)]
    pub operators: bool,
    /// Record both high-resolution sparse stages instead of the structure observations.
    #[facet(args::named, default)]
    pub sparse_operators: bool,
    /// With --sparse-operators, also save 16 complete synthetic Euler
    /// observations (about 105 MiB extra). Exclude these runs from timing.
    #[facet(args::named, default)]
    pub step_inputs: bool,
}
impl ModelTraceArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        eyre::ensure!(
            !(self.operators && self.sparse_operators),
            "Select only one group of operator measurements"
        );
        eyre::ensure!(
            !self.step_inputs || self.sparse_operators,
            "Use --step-inputs with --sparse-operators"
        );
        eyre::ensure!(
            self.capture.is_none()
                || !(self.operators || self.sparse_operators || self.step_inputs),
            "Choose --capture alone or the individual observation switches"
        );
        eyre::ensure!(
            !self.partition || self.decoders.is_some(),
            "Use --partition with --capture contour and --decoders"
        );
        let client = Client::local()?;
        let report = |phase: &str| {
            tracing::info!(phase, "Synthetic reference trace");
            Ok(())
        };
        let mode = self.capture.unwrap_or(if self.step_inputs {
            CaddyCapture::Steps
        } else if self.sparse_operators {
            CaddyCapture::Sparse
        } else if self.operators {
            CaddyCapture::Structure
        } else {
            CaddyCapture::Terminal
        });
        if let Some(root) = self.decoders {
            eyre::ensure!(
                mode == CaddyCapture::Contour,
                "Use --decoders with --capture contour"
            );
            if self.partition {
                return Ok(CliOutput::facet(client.replay_caddy_partition(
                    self.image.as_ref(),
                    root.as_ref(),
                    self.output.as_ref(),
                    report,
                    cancel,
                )?));
            }
            return Ok(CliOutput::facet(client.replay_caddy_export(
                self.image.as_ref(),
                root.as_ref(),
                self.output.as_ref(),
                report,
                cancel,
            )?));
        }
        Ok(CliOutput::facet(client.trace_caddy_with(
            self.image.as_ref(),
            self.output.as_ref(),
            mode,
            report,
            cancel,
        )?))
    }
}
