//! CUDA conditioning and structure decoding share the standalone operators.
//! The supervisor authenticates the staged input and checks every output
//! before the next child may consume it. No image is sent over the command line.
use super::Encoder;
use super::Encoding;
use super::Features;
use super::StructureDecoder;
use super::StructureLatent;
use super::StructureReport;
use super::StructureVolume;
use super::cuda_child;
use super::cuda_mailbox::CudaMailbox;
use super::cuda_mailbox::endpoint;
use super::cuda_stage::CudaStage;
use super::native_job::NativeJob;
use super::structure_volume::occupancy;
use crate::conditioning::Prepared;
use crate::file_io;
use crate::json::Node;
use crate::model::Attention;
use crate::model::DinoEvaluation;
use crate::model::DinoStorage;
use crate::model::Precision;
use crate::model::Role;
use crate::model::WeightReport;
use crate::reference::CADDY_SOURCE;
#[cfg(test)]
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::GpuStageMemory;
use crate::sdk::JobId;
use crate::sdk::Progress;
use crate::sdk::read_record;
use crate::sdk::replace;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use facet_value::Value;
use std::fs::File;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use teamy_cancellation::CancellationScope;

#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub(super) struct Request {
    pub(super) owner: JobId,
    pub(super) input: PathBuf,
    input_sha256: String,
    pub(super) output: PathBuf,
}

impl Request {
    fn authorize(&self, client: &Client, stage: CudaStage) -> Result<(File, Option<CudaMailbox>)> {
        let root = &self.output;
        ensure!(
            root.parent() == Some(client.home())
                && root
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.starts_with(stage.scratch()))
                && root.symlink_metadata()?.is_dir(),
            "Unexpected dense CUDA scratch"
        );
        let saved: Request = read_record(&endpoint(root, stage, "request"))?;
        ensure!(saved == *self, "Dense CUDA request changed");
        match stage {
            CudaStage::Dino => ensure!(
                self.input == client.job_dir(&self.owner)?.join("source")
                    && self.input_sha256 == client.spec(&self.owner)?.input_sha256,
                "Expected the staged PNG for this job"
            ),
            CudaStage::DecodeStructure => ensure!(
                self.input == root.join("flow-Structure/step-12.f32"),
                "Expected the completed Turbo structure latent"
            ),
            _ => {
                eyre::bail!("Expected a dense CUDA operator");
            }
        }
        CudaMailbox::connect(client, self.owner.clone(), root, stage, None)
    }
}

/// Options from the same CLI used by an independent device probe. Extra
/// diagnostics and implicit fixtures are never valid worker requests.
#[derive(Clone, Copy)]
pub(crate) struct DenseFiles<'a> {
    pub(crate) input: Option<&'a str>,
    pub(crate) output: Option<&'a str>,
    pub(crate) compare: bool,
}

impl DenseFiles<'_> {
    fn request(self, owner: JobId, input_sha256: String) -> Result<Request> {
        ensure!(!self.compare, "Unexpected CUDA worker diagnostics");
        Ok(Request {
            owner,
            input: self
                .input
                .ok_or_else(|| eyre!("Missing CUDA input"))?
                .into(),
            input_sha256,
            output: self
                .output
                .ok_or_else(|| eyre!("Missing CUDA output"))?
                .into(),
        })
    }

    pub(crate) fn encode(
        self,
        client: &Client,
        inputs: &[Prepared],
        evaluation: Option<DinoEvaluation>,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<(WeightReport, Vec<Features>, GpuStageMemory)> {
        let Some(id) = CudaMailbox::parent()? else {
            if let Some(control) = evaluation {
                ensure!(
                    self.compare
                        && !inputs.is_empty()
                        && inputs
                            .iter()
                            .all(|image| image.report.source_sha256 == CADDY_SOURCE),
                    "DINOv3 comparisons require the original synthetic tea caddy"
                );
                return Encoder::run_cuda_owned(
                    client,
                    inputs,
                    Arc::new(client.model_lease()?),
                    Some(control),
                    observe,
                    cancel,
                );
            }
            return Encoder::run_cuda_once(client, inputs, observe, cancel);
        };
        ensure!(
            evaluation.is_none(),
            "Unexpected CUDA encoder control in worker"
        );
        let [small, large] = inputs else {
            eyre::bail!("Both DINOv3 grids are required");
        };
        ensure!(
            small.report.resolution == 512
                && large.report.resolution == 1024
                && small.report.source_sha256 == large.report.source_sha256,
            "Expected matching DINOv3 inputs"
        );
        let request = self.request(id, small.report.source_sha256.clone())?;
        let (lease, control) = request.authorize(client, CudaStage::Dino)?;
        let mode = control
            .as_ref()
            .is_some_and(|p| p.backend.bf16_sampler())
            .then_some(DinoEvaluation::Phase);
        CudaMailbox::supervise(control, observe, cancel, |notify| {
            Encoder::run_cuda_owned(client, inputs, Arc::new(lease), mode, notify, cancel)
        })
    }

    pub(crate) fn structure(
        self,
        client: &Client,
        latent: &StructureLatent,
        side: u32,
        precision: Precision,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<StructureVolume> {
        let Some(id) = CudaMailbox::parent()? else {
            return StructureDecoder::run_cuda_precision(
                client, latent, side, precision, observe, cancel,
            );
        };
        ensure!(
            side == 32 && precision == Precision::F32,
            "Expected a float32 32³ grid"
        );
        let request = self.request(id, file_io::digest(latent.bytes(), cancel)?)?;
        let (lease, control) = request.authorize(client, CudaStage::DecodeStructure)?;
        CudaMailbox::supervise(control, observe, cancel, |notify| {
            StructureDecoder::run_cuda_owned(
                client,
                latent,
                side,
                precision,
                Arc::new(lease),
                notify,
                cancel,
            )
        })
    }
}

fn owner(client: &Client) -> Result<JobId> {
    client
        .worker_status()?
        .active
        .ok_or_else(|| eyre!("No active GPU job"))
}

fn verify_weights(record: &WeightReport, role: Role) -> Result<()> {
    let manifest: Value = facet_json::from_str(include_str!("../../../reference/weights.json"))?;
    let expected = manifest.field(role.name())?.field("sha256")?.string()?;
    ensure!(
        record.role == role
            && record.verified_sha256.as_deref() == Some(expected)
            && record.expected_sha256 == expected,
        "Mismatched CUDA weight report"
    );
    Ok(())
}

fn verify_buffer(
    path: &Path,
    size: usize,
    expected: &str,
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    ensure!(path.symlink_metadata()?.is_file(), "Invalid CUDA output");
    let bytes = file_io::read_limited(path, size, cancel)?;
    ensure!(
        bytes.len() == size && file_io::digest(&bytes, cancel)? == expected,
        "CUDA output changed"
    );
    Ok(bytes)
}

pub(super) fn condition(client: &Client, job: &NativeJob<'_>) -> Result<GpuStageMemory> {
    job.cancel.bail_if_cancelled()?;
    let stage = CudaStage::Dino;
    let id = owner(client)?;
    let expected = client
        .worker_status()?
        .backend
        .bf16_sampler()
        .then_some(DinoEvaluation::Phase);
    let request = Request {
        input: client.job_dir(&id)?.join("source"),
        owner: id,
        input_sha256: job.input_sha256.to_owned(),
        output: job.root.to_owned(),
    };
    replace(&endpoint(job.root, stage, "request"), &request)?;
    let mut cmd = cuda_child::command(client, job.root, stage)?;
    cmd.args([
        "--output-format",
        "json",
        "model",
        "encode",
        "--cuda",
        "--image",
    ])
    .arg(&request.input)
    .arg("--output")
    .arg(&request.output);
    let bytes = cuda_child::launch(client, job, job.root, stage, cmd)?;
    let report: Encoding = facet_json::from_slice(&bytes)?;
    verify_weights(&report.weights, Role::Dino)?;
    ensure!(
        report.sequences.len() == 2,
        "Missing CUDA conditioning grid"
    );
    for (sequence, side) in report.sequences.iter().zip([512_u32, 1024]) {
        let tokens = (side / 16).pow(2) + 5;
        let size = usize::try_from(tokens)? * 1024 * 4;
        let path = job.root.join(format!("conditioning-{side}.f32"));
        ensure!(
            sequence.preparation.source_sha256 == request.input_sha256
                && sequence.preparation.resolution == side
                && sequence.shape == [1, tokens, 1024]
                && sequence.evaluation == expected
                && sequence.storage == DinoStorage::F16
                && sequence.attention == Attention::Sdpa
                && sequence.output.as_ref() == Some(&path)
                && sequence.bytes == u64::try_from(size)?
                && sequence.comparison.is_none(),
            "Invalid CUDA DINOv3 receipt"
        );
        drop(verify_buffer(&path, size, &sequence.sha256, job.cancel)?);
    }
    cuda_child::memory(job, stage, report.gpu_stage)
}

pub(super) fn structure(
    client: &Client,
    job: &NativeJob<'_>,
    latent: &Path,
) -> Result<(PathBuf, GpuStageMemory)> {
    job.cancel.bail_if_cancelled()?;
    let stage = CudaStage::DecodeStructure;
    let request = Request {
        owner: owner(client)?,
        input: latent.to_owned(),
        input_sha256: file_io::digest(
            StructureLatent::open(latent, job.cancel)?.bytes(),
            job.cancel,
        )?,
        output: job.root.to_owned(),
    };
    replace(&endpoint(job.root, stage, "request"), &request)?;
    let mut cmd = cuda_child::command(client, job.root, stage)?;
    cmd.args([
        "--output-format",
        "json",
        "model",
        "structure",
        "--cuda",
        "--resolution",
        "32",
        "--precision",
        "f32",
        "--latent",
    ])
    .arg(latent)
    .arg("--output")
    .arg(&request.output);
    let bytes = cuda_child::launch(client, job, job.root, stage, cmd)?;
    let report: StructureReport = facet_json::from_slice(&bytes)?;
    verify_weights(&report.weights, Role::Shape)?;
    let mask = job.root.join("occupancy-32.u8");
    let logits = job.root.join("logits-64.f32");
    ensure!(
        report.precision == Precision::F32
            && report.side == 32
            && report.cells == 32_u32.pow(3)
            && report.latent_sha256 == request.input_sha256
            && report.occupancy_path.as_ref() == Some(&mask)
            && report.logits_path.as_ref() == Some(&logits)
            && report.comparison.is_none(),
        "Invalid CUDA structure decoder receipt"
    );
    let values = verify_buffer(
        &logits,
        64_usize.pow(3) * 4,
        &report.logits_sha256,
        job.cancel,
    )?;
    let grid = verify_buffer(&mask, 32_usize.pow(3), &report.occupancy_sha256, job.cancel)?;
    ensure!(
        occupancy(&values, 32, job.cancel)? == grid
            && report.occupied == grid.iter().copied().map(u32::from).sum::<u32>(),
        "CUDA mask disagrees with the signed logits"
    );
    Ok((mask, cuda_child::memory(job, stage, report.gpu_stage)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::JobSpec;
    use crate::sdk::Settings;
    use crate::sdk::Task;
    use crate::sdk::WorkerStatus;
    use crate::sdk::try_acquire;
    use std::fs;
    use teamy_cancellation::CancellationToken;
    use tempfile::tempdir;

    #[test]
    fn both_dense_passes_need_a_matching_live_full_worker() -> Result<()> {
        let temp = tempdir()?;
        let client = Client::at(temp.path())?;
        let root = client.home().join(".native-test");
        fs::create_dir(&root)?;
        let id = JobId::new();
        let path = client.job_dir(&id)?;
        fs::create_dir_all(&path)?;
        let mut worker = WorkerStatus {
            backend: Backend::NativeCuda,
            running: true,
            generation: JobId::new().to_string(),
            active: Some(id.clone()),
            ..WorkerStatus::default()
        };
        let spec = JobSpec {
            task: Task::GenerateMesh,
            settings: Settings::default().for_backend(Backend::NativeCudaFull),
            input_sha256: "a".repeat(64),
            output: None,
            created_utc_ms: 1,
            generation: worker.generation.clone(),
            recovery_id: Some(id.clone()),
            geometry_source: None,
        };
        replace(&path.join("request.json"), &spec)?;
        let _worker = try_acquire(&client.home().join("worker.lock"))?.expect("private worker");
        let _model = client.model_lease()?;
        let status = client.home().join("worker.json");
        for (stage, input) in [
            (CudaStage::Dino, path.join("source")),
            (
                CudaStage::DecodeStructure,
                root.join("flow-Structure/step-12.f32"),
            ),
        ] {
            let req = Request {
                owner: id.clone(),
                input,
                input_sha256: spec.input_sha256.clone(),
                output: root.clone(),
            };
            let record = endpoint(&root, stage, "request");
            replace(&record, &req)?;
            worker.backend = Backend::NativeCuda;
            replace(&status, &worker)?;
            assert!(req.authorize(&client, stage).is_err());
            worker.backend = Backend::NativeCudaFull;
            replace(&status, &worker)?;
            let changed = Request {
                input_sha256: "0".repeat(64),
                ..req.clone()
            };
            assert!(changed.authorize(&client, stage).is_err());
            let misplaced = Request {
                input: root.join("other"),
                ..req.clone()
            };
            replace(&record, &misplaced)?;
            assert!(misplaced.authorize(&client, stage).is_err());
            replace(&record, &req)?;
            let (lock, supervisor) = req.authorize(&client, stage)?;
            assert!(supervisor.is_some());
            assert!(req.authorize(&client, stage).is_err());
            drop(lock);
            drop(File::create_new(endpoint(&root, stage, "cancel"))?);
            assert!(req.authorize(&client, stage).is_err());
        }
        Ok(())
    }

    #[test]
    fn child_outputs_are_length_and_digest_checked() -> Result<()> {
        let temp = tempdir()?;
        let file = temp.path().join("test.f32");
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let expected = file_io::digest(b"abcd", &cancel)?;
            fs::write(&file, b"abcd")?;
            assert_eq!(verify_buffer(&file, 4, &expected, &cancel)?, b"abcd");
            let _ = verify_buffer(&file, 3, &expected, &cancel).expect_err("oversized");
            let _ = verify_buffer(&file, 5, &expected, &cancel).expect_err("truncated");
            fs::write(&file, b"abce")?;
            let _ = verify_buffer(&file, 4, &expected, &cancel).expect_err("digest changed");
            fs::write(&file, b"abcd")?;
            cancel.request_cancel("test cancellation before reading a device result");
            let _ = verify_buffer(&file, 4, &expected, &cancel).expect_err("cancelled");
            Ok(())
        })
    }
}
