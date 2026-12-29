use super::super::Weights;
use super::super::coarse_control;
use super::super::cuda_mailbox::CudaMailbox;
use super::super::cuda_pass::CudaPass;
use super::super::cuda_stage::CudaStage;
use super::super::stream_control;
use super::access::Access;
use super::access::Placement;
use super::decode_event::DecodeEvent;
use super::decode_request::DecodeRequest;
use super::decoded::Decoded;
use super::dual::Dual;
use super::grid::Grid;
use super::guide::Guide;
use super::inputs::Inputs;
use super::latent::Latent;
use super::layer_probe::LayerProbe;
use super::layers::Layers;
use super::layers::PAGE;
use super::state::State;
use crate::file_io;
use crate::model::DecodeReport;
use crate::model::DecodeTarget;
use crate::model::DecoderBatch;
use crate::model::Precision;
use crate::model::Role;
use crate::reference::DecoderLayers;
use crate::sdk::Client;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::path::Path;
use std::path::absolute;
use std::sync::Arc;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use tch::no_grad;
use teamy_cancellation::CancellationScope;

const BLOCKS: [usize; 4] = [4, 16, 8, 4];

/// A resident sparse shape or appearance decoder. The shape weights serve
/// both the coordinate upsample and the final dual grid.
pub struct SparseDecoder {
    weights: Weights,
    _lease: Arc<File>,
}
impl fmt::Debug for SparseDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SparseDecoder")
            .field("role", &self.weights.report.role)
            .finish_non_exhaustive()
    }
}

fn check_extent(target: DecodeTarget, cells: usize, mask: &str, paged: bool) -> Result<()> {
    let cascade = target == DecodeTarget::Cascade;
    let limit = if cascade { 3269 } else { 13_422 };
    let pinned = if cascade {
        cells == 3280 && mask == coarse_control::MASK
    } else {
        cells == stream_control::POSITIONS && mask == stream_control::MASK
    };
    ensure!(
        cells > 0 && (cells <= limit || (paged && pinned)),
        "CUDA decoder exceeds {limit} input cells. Only the pinned synthetic grid is eligible for a larger paged control"
    );
    Ok(())
}

impl SparseDecoder {
    /// # Errors
    /// Requires one free profile slot and a verified local shape or texture file.
    pub fn load(
        client: &Client,
        target: DecodeTarget,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        Self::load_resident(
            client,
            Arc::new(client.model_lease()?),
            target,
            observe,
            cancel,
        )
    }

    pub(in crate::model::native) fn load_resident(
        client: &Client,
        lease: Arc<File>,
        target: DecodeTarget,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        Self::load_on(client, lease, target, observe, None, cancel)
    }

    fn load_on(
        client: &Client,
        lease: Arc<File>,
        target: DecodeTarget,
        observe: impl FnMut(&Progress),
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let (role, prefix, expected) = match target {
            DecodeTarget::Cascade | DecodeTarget::Surface => (Role::Shape, "shape_dec.", 292),
            DecodeTarget::Texture => (Role::Texture, "txt_dec.", 284),
        };
        let weights = Weights::load_on(
            &client.configuration()?,
            role,
            prefix,
            observe,
            pass,
            cancel,
        )?;
        ensure!(
            weights.len() == expected,
            "Unexpected sparse decoder tensor count"
        );
        Ok(Self {
            weights,
            _lease: lease,
        })
    }

    /// # Errors
    /// Returns mismatched inputs, tensor or write failures and cancellation. Completed
    /// files stay available. The decode.json receipt is written last.
    pub fn decode(
        &self,
        req: &DecodeRequest,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
        let inputs = Inputs::prepare(req, cancel)?;
        self.decode_prepared(req, inputs, observe, cancel)
    }

    /// Validate and materialize user inputs before acquiring the model slot.
    /// # Errors
    /// Propagates input, model loading, cancellation, decoder and output failures.
    pub fn run_once(
        client: &Client,
        req: &DecodeRequest,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
        super::super::require_cpu()?;
        let inputs = Inputs::prepare(req, cancel)?;
        let decoder = Self::load(client, req.target, &mut observe, cancel)?;
        decoder.decode_prepared(req, inputs, observe, cancel)
    }

    /// Decode a single sparse stage on the guarded accelerator in a private process.
    /// The caller must arrange for this process to exit after returning the receipt.
    ///
    /// # Errors
    /// Rejects CPU-only environments, other devices, concurrent owners, unverified
    /// weights, wrong input sizes, inadequate reservations and cancellations.
    pub fn run_cuda_once(
        client: &Client,
        req: &DecodeRequest,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
        Self::cuda(client, req, observe, Placement::Device, None, cancel)
    }

    /// Execute a sparse decoder with host-resident feature grids. The
    /// original in-core cell bounds still apply to all user inputs.
    ///
    /// # Errors
    /// Requires a standalone request and the normal admission checks.
    pub fn run_cuda_streamed(
        client: &Client,
        req: &DecodeRequest,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
        Self::cuda(client, req, observe, Placement::Paged, None, cancel)
    }

    /// Evaluate a paged control with a bounded device copy of the current
    /// input features for each sparse convolution.
    ///
    /// # Errors
    /// Requires the guarded accelerator and a standalone or verified BF16 worker request.
    pub fn run_cuda_cached(
        client: &Client,
        req: &DecodeRequest,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
        Self::cuda(client, req, observe, Placement::Cached, None, cancel)
    }

    /// Compare complete activations in the paged, cached BF16 decoder
    /// with the isolated caddy capture on the same input tensors.
    ///
    /// # Errors
    /// Requires a standalone synthetic run and a complete layer reference.
    pub fn run_cuda_observed(
        client: &Client,
        req: &DecodeRequest,
        reference: &Path,
        batch: Option<DecoderBatch>,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
        Self::cuda(
            client,
            req,
            observe,
            Placement::Cached,
            Some((reference, batch)),
            cancel,
        )
    }

    fn cuda(
        client: &Client,
        req: &DecodeRequest,
        observe: impl FnMut(&Progress),
        placement: Placement,
        reference: Option<(&Path, Option<DecoderBatch>)>,
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
        cancel.bail_if_cancelled()?;
        let paged = placement != Placement::Device;
        ensure!(
            reference.is_none() || req.precision == Precision::Bf16,
            "Use the observed activations only with the BF16 decoder"
        );
        ensure!(
            req.precision == Precision::F32 || paged,
            "CUDA bfloat16 decoder observations require --stream"
        );
        let (owner, mailbox) = CudaMailbox::attach_decoder(client, req)?;
        ensure!(
            mailbox.as_ref().is_none_or(|parent| {
                placement
                    == if parent.backend.bf16_sampler() {
                        Placement::Cached
                    } else {
                        Placement::Device
                    }
            }),
            "The worker and decoder page settings must agree"
        );
        ensure!(
            reference.is_none() || mailbox.is_none(),
            "Decoder layer observations are standalone only"
        );
        let lease = Arc::new(owner);
        let worker_batch = mailbox
            .as_ref()
            .and_then(|p| DecoderBatch::worker(p.backend, req.target));
        CudaMailbox::supervise(mailbox, observe, cancel, |mut observe| {
            let mut inputs = Inputs::prepare(req, cancel)?;
            check_extent(
                req.target,
                inputs.latent.grid.xyz.len(),
                &inputs.latent.occupancy_sha256,
                paged,
            )?;
            let batch = reference.and_then(|(_, mode)| mode).or(worker_batch);
            let comparison = reference
                .map(|(path, _)| {
                    DecoderLayers::read(
                        path,
                        req.target,
                        &inputs.latent.occupancy_sha256,
                        &inputs.latent.sample_sha256,
                        cancel,
                    )
                })
                .transpose()?;
            let mut pass = CudaPass::start(client, req.target.into(), cancel)?;
            pass.before("sparse decoder parameter read", cancel)?;
            let mut network = Self::load_on(
                client,
                Arc::clone(&lease),
                req.target,
                &mut observe,
                Some(&pass),
                cancel,
            )?;
            pass.before("sparse decoder transfer", cancel)?;
            network.weights.move_to_cuda(&mut pass, cancel)?;
            if !paged {
                inputs.latent.features = inputs.latent.features.f_to_device(Device::Cuda(0))?;
            }
            pass.before("sparse decoder evaluation", cancel)?;
            let mut access = Access::new(&pass, req.target, placement);
            access.probe = comparison.map(LayerProbe::new);
            access.batch = batch;
            let (decoded, mut report, start) =
                network.compute(req, inputs, &mut observe, &access, cancel)?;
            drop(network);
            report.gpu_stage = Some(pass.finish(CudaStage::Decode(req.target).label(), cancel)?);
            Self::save(decoded, report, start, observe, cancel)
        })
    }

    fn decode_prepared(
        &self,
        req: &DecodeRequest,
        inputs: Inputs,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
        let (decoded, report, start) =
            self.compute(req, inputs, &mut observe, &Access::default(), cancel)?;
        Self::save(decoded, report, start, observe, cancel)
    }

    fn compute(
        &self,
        req: &DecodeRequest,
        inputs: Inputs,
        mut observe: impl FnMut(&Progress),
        access: &Access<'_>,
        cancel: &CancellationScope,
    ) -> Result<(Decoded, DecodeReport, Instant)> {
        let pass = access.gpu;
        let texture = req.target == DecodeTarget::Texture;
        ensure!(
            texture == (self.weights.report.role == Role::Texture),
            "Wrong resident sparse decoder"
        );
        let Inputs {
            latent,
            guide,
            guide_sha256,
        } = inputs;
        let mut report = DecodeReport {
            target: req.target,
            precision: req.precision,
            gpu_stage: None,
            cached_source_bytes: None,
            batch: access.batch,
            layers: None,
            host_page_rows: (pass.is_some() && latent.features.device() == Device::Cpu)
                .then_some(access.batch.map_or(PAGE, DecoderBatch::row_limit)),
            weights: self.weights.report.clone(),
            occupancy_sha256: latent.occupancy_sha256.clone(),
            latent_sha256: latent.sample_sha256.clone(),
            guide_sha256,
            grid_counts: vec![latent.grid.xyz.len()],
            output_cells: 0,
            triangles: None,
            output: absolute(&req.output)?,
            files: BTreeMap::new(),
            progress: Progress {
                phase: format!("{:?} · sparse projection", req.target),
                items_total: Some(38),
                eta_basis: EtaBasis::Unavailable,
                ..Progress::default()
            },
        };
        let start = Instant::now();
        observe(&report.progress);
        let mut step = |event: DecodeEvent<'_>| -> Result<()> {
            cancel.bail_if_cancelled()?;
            let (name, n) = match event {
                DecodeEvent::Operation(name, n) => (name, n),
                DecodeEvent::Cells(progress) => {
                    observe(progress);
                    return Ok(());
                }
            };
            if let Some(gpu) = pass {
                gpu.block(cancel)?;
            }
            if let Some(n) = n {
                report.grid_counts.push(n);
            }
            report.progress.items_done += 1;
            report.progress.phase = format!("{:?} · {name}", req.target);
            report.progress.measure(start.elapsed());
            observe(&report.progress);
            Ok(())
        };
        let decoded = no_grad(|| self.run(req.target, latent, guide, &mut step, access, cancel))?;
        report.cached_source_bytes = access.cached_bytes();
        report.layers = access.probe.as_ref().map(LayerProbe::report).transpose()?;
        Ok((decoded, report, start))
    }

    fn save(
        decoded: Decoded,
        mut report: DecodeReport,
        start: Instant,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
        decoded.save(&mut report, cancel)?;
        report.progress.items_done += 1;
        report.progress.phase = format!("{:?} · saved", report.target);
        report.progress.measure(start.elapsed());
        let bytes = facet_json::to_string(&report)?;
        file_io::write_new(&report.output.join("decode.json"), bytes.as_bytes(), cancel)?;
        observe(&report.progress);
        Ok(report)
    }

    fn run(
        &self,
        target: DecodeTarget,
        latent: Latent,
        mut guide: Guide,
        mut step: impl FnMut(DecodeEvent<'_>) -> Result<()>,
        access: &Access<'_>,
        cancel: &CancellationScope,
    ) -> Result<Decoded> {
        let pass = access.gpu;
        let layers = Layers {
            weights: &self.weights,
            access,
            cancel,
        };
        access.record("", "input", &latent.features, cancel)?;
        let projected = layers.linear(&latent.features, "from_latent")?;
        access.record("", "projection", &projected, cancel)?;
        let mut group = State::new(latent.grid, projected, cancel)?;
        step(DecodeEvent::Operation("projection", None))?;
        for (level, count) in BLOCKS.into_iter().enumerate() {
            if let Some(gpu) = pass {
                gpu.before(&format!("{target:?} sparse level {level}"), cancel)?;
            }
            for block in 0..count {
                let name = format!("blocks.{level}.{block}");
                layers.residual(&mut group, &name)?;
                step(DecodeEvent::Operation(&name, None))?;
            }
            let key = format!("blocks.{level}.{count}");
            if target != DecodeTarget::Texture {
                guide.0.push(layers.predict(&group, &key)?);
            }
            let (next, picks) = group.grid.refine(&guide.0[level], cancel)?;
            if target == DecodeTarget::Cascade && level == 3 {
                // The final feature projection cannot affect the selected coordinates.
                // The next sampler consumes only the quantized occupancy mask.
                step(DecodeEvent::Operation(
                    "cascade coordinates",
                    Some(next.xyz.len()),
                ))?;
                return Ok(Decoded::Cascade(next.cascade(cancel)?));
            }
            if level + 1 == BLOCKS.len() {
                let mut unit = Progress {
                    phase: format!("{target:?} · {}³ cells", next.side),
                    items_total: Some(u64::try_from(next.xyz.len())?),
                    ..Progress::default()
                };
                let mut begin = None;
                let out = layers.finish(group, &key, &next, &picks, |done| {
                    let started = begin.get_or_insert_with(Instant::now);
                    unit.items_done = u64::try_from(done)?;
                    unit.measure(started.elapsed());
                    step(DecodeEvent::Cells(&unit))
                })?;
                step(DecodeEvent::Operation(
                    &format!("{}³ grid", next.side),
                    Some(next.xyz.len()),
                ))?;
                let device = if pass.is_some() && out.f_kind()? == Kind::BFloat16 {
                    Device::Cuda(0)
                } else {
                    Device::Cpu
                };
                if let Some(gpu) = pass {
                    gpu.block(cancel)?;
                }
                return Self::finish(target, &next, &out.f_to_device(device)?, guide, cancel);
            }
            group = layers.expand(group, &key, next, &picks)?;
            step(DecodeEvent::Operation(
                &format!("{}³ grid", group.grid.side),
                Some(group.grid.xyz.len()),
            ))?;
        }
        eyre::bail!("No final sparse layer");
    }
    fn finish(
        target: DecodeTarget,
        grid: &Grid,
        out: &Tensor,
        guide: Guide,
        cancel: &CancellationScope,
    ) -> Result<Decoded> {
        cancel.bail_if_cancelled()?;
        ensure!(
            out.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Non-finite sparse decoder output"
        );
        if target == DecodeTarget::Texture {
            ensure!(
                out.size2()?.1 == 6,
                "Expected six decoded material channels"
            );
            let materials = out
                .f_mul_scalar(0.5)?
                .f_add_scalar(0.5)?
                .f_to_kind(Kind::Float)?
                .f_to_device(Device::Cpu)?
                .f_contiguous()?;
            let mut terms = vec![0_f32; materials.numel()];
            materials.f_copy_data(&mut terms, materials.numel())?;
            return Ok(Decoded::Texture(terms));
        }
        Ok(Decoded::Surface(
            Dual::from_logits(grid, out, cancel)?,
            guide,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_pinned_grid_can_exceed_the_in_core_extent_on_a_separate_graph() -> Result<()> {
        for (target, limit, count, hash) in [
            (DecodeTarget::Cascade, 3269, 3280, coarse_control::MASK),
            (DecodeTarget::Surface, 13422, 13469, stream_control::MASK),
            (DecodeTarget::Texture, 13422, 13469, stream_control::MASK),
        ] {
            check_extent(target, limit, "user", false)?;
            check_extent(target, limit, "user", true)?;
            check_extent(target, count, hash, true)?;
            for (n, digest, paged) in [
                (count, hash, false),
                (count + 1, hash, true),
                (count, "user", true),
                (0, hash, true),
            ] {
                let _ = check_extent(target, n, digest, paged).expect_err("wrong extent");
            }
        }
        Ok(())
    }
}
