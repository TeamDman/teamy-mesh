use super::machine::IMAGE;
use super::machine::Machine;
use super::session::Session;
use super::trace_part::TracePart;
use super::trace_set::TraceSet;
use crate::asset::Asset;
use crate::asset::Inspection;
use crate::file_io;
use crate::sdk::Client;
use crate::sdk::GpuStageMemory;
use crate::sdk::Settings;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

pub(super) const SOURCE: &str = "5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9";

/// A cold, instrumented Turbo Hybrid reference prediction on the fixed
/// transparent tea caddy. Tensor reads affect timings. Exclude them from
/// normal performance comparisons.
#[derive(Debug, Facet)]
pub struct CaddyTrace {
    pub source_sha256: String,
    pub image_id: String,
    pub weights_manifest_sha256: String,
    pub settings: Settings,
    pub parts: Vec<TracePart>,
    pub glb_sha256: String,
    pub inspection: Inspection,
    pub worker_ms: u64,
    pub stage_seconds: BTreeMap<String, f64>,
    pub gpu_stages: Vec<GpuStageMemory>,
    pub output: PathBuf,
}

impl Client {
    /// Capture the original network's terminal tensors through the same
    /// rootless, network-isolated and GPU-guarded session as normal jobs.
    /// The source must be the exact known synthetic PNG. No profile input
    /// or arbitrary customer image can be selected.
    ///
    /// # Errors
    /// Returns input, configuration, admission, protocol, audit, publication
    /// and cancellation failures. Only trace.json marks a complete output.
    pub fn trace_caddy(
        &self,
        image: &Path,
        output: &Path,
        progress: impl FnMut(&str) -> Result<()>,
        cancel: &CancellationScope,
    ) -> Result<CaddyTrace> {
        self.trace_caddy_diagnostic(image, output, false, progress, cancel)
    }

    /// Optionally record structure observations for comparison with the native model.
    ///
    /// # Errors
    /// The same input, isolation, memory and transfer checks as `trace_caddy`
    /// apply. Missing or mismatched operator rows also fail the capture.
    pub fn trace_caddy_diagnostic(
        &self,
        image: &Path,
        output: &Path,
        operators: bool,
        mut progress: impl FnMut(&str) -> Result<()>,
        cancel: &CancellationScope,
    ) -> Result<CaddyTrace> {
        let source = file_io::read_limited(image, 1024 * 1024, cancel)?;
        let source_sha256 = file_io::digest(&source, cancel)?;
        ensure!(
            source_sha256 == SOURCE,
            "Use the pinned synthetic tea caddy PNG"
        );
        let output = absolute(output)?;
        ensure!(
            !output.try_exists()? && output.parent().is_some_and(Path::is_dir),
            "Choose a new output folder under an existing directory"
        );
        let settings = Settings::default();
        ensure!(
            !self.worker_status()?.running,
            "Use an idle profile for this isolated measurement"
        );
        progress("checking reference")?;
        let config = self.configuration()?;
        config.validate(settings.variant)?;
        let machine = Machine::discover(&config, cancel)?;
        let mut capture = TraceSet::new(operators);
        let mut session = Session::start(self, &machine, &config, settings, cancel)?;
        let job = session.exchange(settings, &source, &mut progress, Some(&mut capture), cancel);
        session.stop()?;
        drop(session);
        let result = job?;
        ensure!(
            capture.complete() && result.warm == Some(false) && !result.gpu_stages.is_empty(),
            "Expected a complete cold caddy trace"
        );
        progress("auditing reference GLB")?;
        let inspection = Asset::decode(&result.bytes, cancel)?.inspect(cancel)?;
        let glb_sha256 = file_io::digest(&result.bytes, cancel)?;
        let worker_ms = result
            .worker_ms
            .ok_or_else(|| eyre!("Missing trace duration"))?;
        let weights_manifest_sha256 =
            file_io::digest(include_bytes!("../../reference/weights.json"), cancel)?;
        progress("saving synthetic capture")?;
        fs::create_dir(&output)?;
        let parts = capture.publish(&output, cancel)?;
        file_io::write_new(&output.join("model.glb"), &result.bytes, cancel)?;
        let report = CaddyTrace {
            source_sha256,
            image_id: IMAGE.to_owned(),
            weights_manifest_sha256,
            settings,
            parts,
            glb_sha256,
            inspection,
            worker_ms,
            stage_seconds: result.stage_seconds,
            gpu_stages: result.gpu_stages,
            output,
        };
        file_io::write_new(
            &report.output.join("trace.json"),
            facet_json::to_string(&report)?.as_bytes(),
            cancel,
        )?;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    use tempfile::tempdir;
    #[test]
    fn refuse_unrecognized_input_before_accessing_any_runtime() -> Result<()> {
        let root = tempdir()?;
        let image = root.path().join("fixture.png");
        let output = root.path().join("capture");
        let profile = root.path().join("should-not-exist");
        fs::write(&image, b"synthetic test only")?;
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let issue = Client::at(&profile)?
                .trace_caddy(
                    &image,
                    &output,
                    |_| Err(eyre!("unexpected progress")),
                    &cancel,
                )
                .expect_err("unrecognized input accepted");
            assert!(issue.to_string().contains("synthetic tea caddy"));
            let diagnostic = Client::at(&profile)?
                .trace_caddy_diagnostic(
                    &image,
                    &output,
                    true,
                    |_| Err(eyre!("unexpected progress")),
                    &cancel,
                )
                .expect_err("unrecognized diagnostic input accepted");
            assert!(diagnostic.to_string().contains("synthetic tea caddy"));
            assert!(!output.exists() && !profile.exists());
            Ok(())
        })
    }
}
