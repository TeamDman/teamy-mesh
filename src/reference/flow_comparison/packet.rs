use crate::file_io;
use crate::model::SampleCheckpoint;
use crate::model::Schedule;
use crate::model::Stage;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

const MAX_HEADER: usize = 65536;

#[derive(Facet)]
pub(super) struct Header {
    stage: Stage,
    seed: u32,
    weights: String,
    conditioning: String,
    occupancy: Option<String>,
    shape: Option<String>,
    device: String,
    dtype: String,
    total: usize,
    version: String,
    pub(super) noise: String,
    version_format: u32,
    completed: usize,
    sigmas: [f32; 2],
    guidance: f32,
    previous: String,
    pub(super) latent: String,
    pub(super) seconds: f64,
}

impl Header {
    fn validate(
        &self,
        native: &SampleCheckpoint,
        plan: &Schedule,
        prior: Option<&Self>,
    ) -> Result<()> {
        let step = plan.steps[native.completed - 1];
        ensure!(
            self.version_format == 1
                && self.device == "cpu"
                && self.dtype == "torch.float32"
                && self.version == "2.11.0+cu128"
                && self.seconds.is_finite()
                && self.seconds >= 0.0,
            "Invalid CPU reference header"
        );
        ensure!(
            self.stage == native.stage
                && self.seed == native.seed
                && self.completed == native.completed
                && self.total == plan.steps.len()
                && self.sigmas.map(f32::to_bits) == [step.sigma, step.next_sigma].map(f32::to_bits)
                && self.guidance.to_bits() == step.guidance.to_bits(),
            "Incompatible reference schedule at step {}",
            native.completed
        );
        ensure!(
            self.weights == native.weights_sha256
                && self.conditioning == native.conditioning_sha256
                && self.occupancy == native.occupancy_sha256
                && self.shape == native.shape_sha256,
            "Different CPU reference inputs at step {}",
            native.completed
        );
        ensure!(
            self.noise.len() == 64
                && self.noise.bytes().all(|b| b.is_ascii_hexdigit())
                && prior.is_none_or(|h| self.noise == h.noise)
                && self.previous == prior.map_or(&self.noise, |h| &h.latent).as_str(),
            "Broken CPU reference chain at step {}",
            native.completed
        );
        Ok(())
    }
}

pub(super) fn read(
    root: &Path,
    native: &SampleCheckpoint,
    schedule: &Schedule,
    prior: Option<&Header>,
    cancel: &CancellationScope,
) -> Result<(Header, Vec<u8>)> {
    let file = root.join(format!("step-{:02}.bin", native.completed));
    let length = native.tokens * 32 * 4;
    let mut payload = file_io::read_limited(&file, length + MAX_HEADER + 4, cancel)?;
    ensure!(payload.len() >= 4, "Incomplete CPU packet length");
    let metadata = usize::try_from(u32::from_le_bytes(payload[..4].try_into()?))?;
    ensure!(
        (2..=MAX_HEADER).contains(&metadata) && payload.len() == 4 + metadata + length,
        "Invalid CPU packet size"
    );
    let header: Header = facet_json::from_slice(&payload[4..metadata + 4])?;
    header.validate(native, schedule, prior)?;
    payload.copy_within(4 + metadata.., 0);
    payload.truncate(length);
    ensure!(
        file_io::digest(&payload, cancel)? == header.latent,
        "Damaged CPU reference payload"
    );
    Ok((header, payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Node;
    use crate::model::Precision;
    use crate::reference::FlowComparison;
    use crate::sdk::Variant;
    use facet_value::Value;
    use std::fs;
    use teamy_cancellation::CancellationToken;
    use tempfile::tempdir;

    fn write(folder: &Path, h: &Header, data: &[u8]) -> Result<()> {
        let json = facet_json::to_string(h)?;
        let length = u32::try_from(json.len())?.to_le_bytes();
        let bytes = [length.as_slice(), json.as_bytes(), data].concat();
        fs::write(folder.join(format!("step-{:02}.bin", h.completed)), bytes)?;
        Ok(())
    }

    fn header(digest: &str) -> Result<Header> {
        let settings: Value = facet_json::from_str(include_str!("../../../reference/caddy.json"))?;
        let params: Value = facet_json::from_str(include_str!("../../../reference/weights.json"))?;

        Ok(Header {
            stage: Stage::Structure,
            seed: 42,
            weights: params.field("turbo")?.field("sha256")?.string()?.into(),
            conditioning: settings.field("conditioning512")?.string()?.into(),
            occupancy: None,
            shape: None,
            device: "cpu".into(),
            dtype: "torch.float32".into(),
            total: 12,
            version: "2.11.0+cu128".into(),
            noise: "a".repeat(64),
            version_format: 1,
            completed: 1,
            sigmas: [0.; 2],
            guidance: 0.,
            previous: "a".repeat(64),
            latent: digest.to_owned(),
            seconds: 1.,
        })
    }

    #[test]
    fn require_full_lineage_and_preserve_partial_and_failed_results() -> Result<()> {
        let root = tempdir()?;
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let folder = root.path();
            let plan = Schedule::new(Stage::Structure, Variant::Turbo, 42)?;
            let blank = vec![0_u8; 4096 * 32 * 4];
            let digest = file_io::digest(&blank, &scope)?;
            let mut h = header(&digest)?;
            for completed in 1..=2 {
                let step = plan.steps[completed - 1];
                h.completed = completed;
                h.sigmas = [step.sigma, step.next_sigma];
                h.guidance = step.guidance;
                write(folder, &h, &blank)?;
                let mut payload = blank.clone();
                if completed == 2 {
                    payload[8..12].copy_from_slice(&0.001_f32.to_le_bytes());
                }
                let check = SampleCheckpoint {
                    stage: h.stage,
                    variant: Variant::Turbo,
                    seed: 42,
                    completed,
                    precision: Precision::F32,
                    format: 1,
                    cuda: false,
                    evaluation: None,
                    tokens: 4096,
                    weights_sha256: h.weights.clone(),
                    conditioning_sha256: h.conditioning.clone(),
                    occupancy_sha256: None,
                    shape_sha256: None,
                    latent_sha256: file_io::digest(&payload, &scope)?,
                };
                fs::write(
                    folder.join(format!("step-{completed:02}.json")),
                    facet_json::to_string(&check)?,
                )?;
                fs::write(folder.join(format!("step-{completed:02}.f32")), payload)?;
                h.previous.clone_from(&digest);
            }
            let measure = |n| FlowComparison::measure(folder, folder, None, n, &scope);
            let first = measure(Some(1))?;
            assert!(first.passed && !first.complete);
            let second = measure(Some(2))?;
            assert!(!second.passed && !second.complete);
            assert!(second.steps[0].passed && !second.steps[1].passed);
            assert_eq!(second.steps[1].first_cell_over_limit, Some([0, 0, 2]));
            let _ = measure(None).expect_err("Incomplete run accepted");
            h.previous = "b".repeat(64);
            write(folder, &h, &blank)?;
            let _ = measure(Some(2)).expect_err("Broken chain accepted");
            h.previous = digest;
            h.sigmas[0] = 0.;
            write(folder, &h, &blank)?;
            let _ = measure(Some(2)).expect_err("Changed schedule accepted");
            fs::write(folder.join("step-01.bin"), [1, 2, 3])?;
            let _ = measure(Some(1)).expect_err("Truncated packet accepted");
            Ok(())
        })
    }
}
