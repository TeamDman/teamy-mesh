use super::DecodeRequest;
use super::Encoder;
use super::Flow;
use super::SampleRequest;
use super::Sampling;
use super::SparseDecoder;
use super::StructureDecoder;
use super::StructureLatent;
use super::decoded_mesh::DecodedMesh;
use super::native_job::NativeJob;
use crate::asset::SourceImage;
use crate::file_io;
use crate::model::Attention;
use crate::model::DecodeTarget;
use crate::model::DinoStorage;
use crate::model::Precision;
use crate::model::Stage;
use crate::model::StructureEvaluation;
use crate::reconstruction::AssemblyReport;
use crate::reconstruction::AssemblyRequest;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::JobCheckpoint;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::array::from_fn;
use std::fs::File;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use tempfile::Builder;

/// One resident pipeline per profile, lazy by stage. The four non-overlapping flow
/// prefixes share a pinned checkpoint. Each decoder is loaded once. In particular
/// the two shape decodes use one set of weights and one profile lease.
pub(super) struct Pipeline {
    client: Client,
    lease: Arc<File>,
    pub(super) variant: Variant,
    encoder: Option<Encoder>,
    flows: [Option<Flow>; 4],
    backend: Backend,
    structure: Option<StructureDecoder>,
    shape: Option<SparseDecoder>,
    texture: Option<SparseDecoder>,
    decoded: Option<DecodedMesh>,
}

fn resident<T>(slot: &mut Option<T>, load: impl FnOnce() -> Result<T>) -> Result<&T> {
    if slot.is_none() {
        *slot = Some(load()?);
    }
    slot.as_ref().ok_or_else(|| eyre!("Missing resident stage"))
}

impl Pipeline {
    pub(super) fn new(client: &Client, variant: Variant, backend: Backend) -> Result<Self> {
        let lease = Arc::new(client.model_lease()?);
        client.configuration()?.validate(variant)?;
        Ok(Self {
            client: client.clone(),
            lease,
            variant,
            encoder: None,
            flows: from_fn(|_| None),
            backend,
            structure: None,
            shape: None,
            texture: None,
            decoded: None,
        })
    }

    /// Completed retry checkpoints can bypass individual flow loads.
    pub(super) fn fully_loaded(&self) -> bool {
        // Full CUDA retains the decoded pair but releases every parameter
        // set after its pass. Only an export-only revision can be warm.
        self.encoder.is_some()
            && self.structure.is_some()
            && (self.backend.cuda()
                || (self.shape.is_some()
                    && self.texture.is_some()
                    && self.flows.iter().all(Option::is_some)))
    }

    pub(super) fn can_reuse(&self, job: &NativeJob<'_>) -> bool {
        self.decoded.as_ref().is_some_and(|item| item.matches(job))
    }

    pub(super) fn keep_resident(&mut self, job: &NativeJob<'_>, export_only: bool) -> bool {
        DecodedMesh::recover(&mut self.decoded, job.cancel, export_only)
    }

    pub(super) fn generate(
        &mut self,
        job: &mut NativeJob<'_>,
        source: Vec<u8>,
    ) -> Result<(Vec<u8>, AssemblyReport)> {
        let reused = self.can_reuse(job);
        if reused {
            drop(source);
            job.reporter
                .stage("Reusing decoded geometry and materials")?;
        } else {
            // Replace the previous revision only after both decoders succeed.
            // Its files remain private to the current model and profile.
            let predicted = self.predict(job, source)?;
            if let Some(session) = job.session.take() {
                session
                    .into_inner()
                    .ok_or_else(|| eyre!("Missing CUDA session"))?
                    .finish()?;
            }
            self.decoded = Some(predicted);
        }
        let decoded = self
            .decoded
            .as_mut()
            .ok_or_else(|| eyre!("Missing decoded mesh"))?;
        job.measure("native GLB export", |j| {
            let request = AssemblyRequest {
                input: decoded.verified(j.settings.material_sampling, j.cancel)?,
                output: j.root.join("reconstruction.glb"),
                preserve: false,
                triangles: j.settings.triangles,
                texture: j.settings.texture,
                remesh: j.settings.remesh,
                postprocess: j.settings.postprocess,
                contour: j.settings.contour,
                reduction: j.settings.reduction,
                uv_mode: j.settings.uv_mode,
            };
            let receipt = request.assemble_with(&mut decoded.session, j.observe(), j.cancel)?;
            let bytes = file_io::read(&receipt.output, j.cancel)?;
            ensure!(
                file_io::digest(&bytes, j.cancel)? == receipt.sha256,
                "Generated mesh changed during finalization"
            );
            Ok((bytes, receipt))
        })
    }

    fn predict(&mut self, job: &mut NativeJob<'_>, source: Vec<u8>) -> Result<DecodedMesh> {
        job.measure("image encoding", |j| self.condition(j, source))?;
        let structure = job.measure("structure sampling", |j| {
            self.sample(j, Stage::Structure, None, None)
        })?;
        let mask32 = job.measure("structure decoding", |j| self.occupancy(j, &structure))?;
        job.reporter.occupancy(&mask32, job.cancel)?;
        let coarse = job.measure("coarse shape sampling", |j| {
            self.sample(j, Stage::Shape512, Some(&mask32), None)
        })?;
        let cascade = job.measure("cascade upsampling", |j| {
            self.decode(j, DecodeTarget::Cascade, &mask32, &coarse, None, j.root)
        })?;
        let mask64 = cascade.join("occupancy-64.u8");
        job.reporter.occupancy(&mask64, job.cancel)?;
        let shape = job.measure("fine shape sampling", |j| {
            self.sample(j, Stage::Shape1024, Some(&mask64), None)
        })?;
        let directory = Builder::new()
            .prefix(".decoded-")
            .tempdir_in(self.client.home())?;
        let surface = job.measure("surface decoding", |j| {
            self.decode(
                j,
                DecodeTarget::Surface,
                &mask64,
                &shape,
                None,
                directory.path(),
            )
        })?;
        let texture = job.measure("texture sampling", |j| {
            self.sample(j, Stage::Texture, Some(&mask64), Some(&shape))
        })?;
        let appearance = job.measure("material decoding", |j| {
            self.decode(
                j,
                DecodeTarget::Texture,
                &mask64,
                &texture,
                Some(surface.join("subdivisions.bin")),
                directory.path(),
            )
        })?;
        DecodedMesh::record(job, directory, surface, appearance, &mask64)
    }

    fn condition(&mut self, job: &NativeJob<'_>, bytes: Vec<u8>) -> Result<()> {
        if self.backend.full_cuda() {
            // The child opens the original verified, staged PNG by job ID.
            drop(bytes);
            let memory = super::cuda_dense::condition(&self.client, job)?;
            return job.reporter.gpu_stage(memory);
        }
        let image = SourceImage::decode(bytes, job.cancel)?;
        let encoder = resident(&mut self.encoder, || {
            Encoder::load_resident(
                &self.client,
                Arc::clone(&self.lease),
                DinoStorage::default(),
                job.observe(),
                job.cancel,
            )
        })?;
        for side in [512, 1024] {
            let prepared = image.prepare(side, job.cancel)?;
            let mut features =
                encoder.encode(&prepared, Attention::default(), job.observe(), job.cancel)?;
            features.save(
                &job.root.join(format!("conditioning-{side}.f32")),
                job.cancel,
            )?;
        }
        Ok(())
    }

    fn sample(
        &mut self,
        job: &NativeJob<'_>,
        stage: Stage,
        occupancy: Option<&Path>,
        shape: Option<&Path>,
    ) -> Result<PathBuf> {
        let side = match stage {
            Stage::Structure | Stage::Shape512 => 512,
            Stage::Shape1024 | Stage::Texture => 1024,
        };
        let bf16 = self.backend.bf16_sampler();
        let request = SampleRequest {
            stage,
            variant: self.variant,
            seed: job.settings.seed,
            precision: if bf16 {
                Precision::Bf16
            } else {
                Precision::F32
            },
            conditioning: job.root.join(format!("conditioning-{side}.f32")),
            occupancy: occupancy.map(Path::to_owned),
            shape: shape.map(Path::to_owned),
            output: job.root.join(format!("flow-{stage:?}")),
            until: None,
            resume: None,
        };
        let mut prepared = Sampling::prepare(&request, job.cancel)?;
        // The supervisor remains CPU-only. It validates the next recorded
        // step before launching a short-lived, independently guarded sampler.
        if self.backend.cuda() {
            prepared.checkpoint.cuda = true;
            prepared.checkpoint.format =
                StructureEvaluation::worker_format(self.backend).unwrap_or(2);
            if bf16 {
                let saved = &mut prepared.checkpoint;
                let mask = saved.occupancy_sha256.as_deref();
                if let Some(issue) = StructureEvaluation::grid_limit(stage, saved.tokens, mask) {
                    return Err(issue.into());
                }
                ensure!(
                    StructureEvaluation::worker_extent(stage, saved.tokens, mask),
                    "Invalid BF16 {stage:?} occupancy record for {} positions",
                    saved.tokens
                );
                saved.evaluation = Some(StructureEvaluation::bf16_worker(stage));
            }
        }
        if let Some(directory) = job.recovery {
            let complete = prepared.recover(directory, job.cancel)?;
            if prepared.checkpoint.completed > 0 {
                job.reporter.checkpoint(JobCheckpoint {
                    stage,
                    completed: prepared.checkpoint.completed,
                    total: prepared.plan.steps.len(),
                    restored: true,
                })?;
                job.reporter.stage(&format!(
                    "{stage:?} · restored step {}/{}",
                    prepared.checkpoint.completed, prepared.last
                ))?;
            }
            if let Some(latent) = complete {
                return Ok(latent);
            }
        }
        if self.backend.cuda() {
            let (path, memory) = super::cuda_child::sample(&self.client, job, &request, &prepared)?;
            job.reporter.gpu_stage(memory)?;
            return Ok(path);
        }
        let flow = resident(&mut self.flows[stage as usize], || {
            Flow::load_resident(
                &self.client,
                Arc::clone(&self.lease),
                stage,
                self.variant,
                job.observe(),
                job.cancel,
            )
        })?;
        let result = flow.sample_with_receipts(
            prepared,
            job.observe(),
            |receipt| job.reporter.checkpoint(receipt),
            job.cancel,
        )?;
        ensure!(result.complete, "Incomplete native flow");
        Ok(result.latent)
    }

    fn occupancy(&mut self, job: &NativeJob<'_>, latent: &Path) -> Result<PathBuf> {
        if self.backend.full_cuda() {
            let (mask, memory) = super::cuda_dense::structure(&self.client, job, latent)?;
            job.reporter.gpu_stage(memory)?;
            return Ok(mask);
        }
        let input = StructureLatent::open(latent, job.cancel)?;
        let decoder = resident(&mut self.structure, || {
            StructureDecoder::load_resident(
                &self.client,
                Arc::clone(&self.lease),
                job.observe(),
                job.cancel,
            )
        })?;
        let grid = decoder.decode(&input, 32, Precision::F32, job.observe(), job.cancel)?;
        file_io::write_new(
            &job.root.join("occupancy-32.u8"),
            grid.occupancy(),
            job.cancel,
        )
    }

    fn decode(
        &mut self,
        job: &NativeJob<'_>,
        target: DecodeTarget,
        mask: &Path,
        latent: &Path,
        guide: Option<PathBuf>,
        folder: &Path,
    ) -> Result<PathBuf> {
        let request = DecodeRequest {
            target,
            occupancy: mask.to_owned(),
            latent: latent.to_owned(),
            guide,
            precision: if self.backend.bf16_vae() {
                Precision::Bf16
            } else {
                Precision::F32
            },
            output: folder.join(format!("decode-{target:?}")),
        };
        if self.backend.cuda() {
            let (output, memory) = super::cuda_child::decode(&self.client, job, &request)?;
            job.reporter.gpu_stage(memory)?;
            return Ok(output);
        }
        let slot = if target == DecodeTarget::Texture {
            &mut self.texture
        } else {
            &mut self.shape
        };
        let decoder = resident(slot, || {
            SparseDecoder::load_resident(
                &self.client,
                Arc::clone(&self.lease),
                target,
                job.observe(),
                job.cancel,
            )
        })?;
        Ok(decoder.decode(&request, job.observe(), job.cancel)?.output)
    }
}
