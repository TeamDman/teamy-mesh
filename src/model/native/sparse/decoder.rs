use super::super::Weights;
use super::decode_request::DecodeRequest;
use super::decoded::Decoded;
use super::dual::Dual;
use super::grid::Grid;
use super::guide::Guide;
use super::inputs::Inputs;
use super::latent::Latent;
use super::layers::Layers;
use super::state::State;
use crate::file_io;
use crate::model::DecodeReport;
use crate::model::DecodeTarget;
use crate::model::Role;
use crate::sdk::Client;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::path::absolute;
use std::sync::Arc;
use std::time::Instant;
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
        cancel.bail_if_cancelled()?;
        let (role, prefix, expected) = match target {
            DecodeTarget::Cascade | DecodeTarget::Surface => (Role::Shape, "shape_dec.", 292),
            DecodeTarget::Texture => (Role::Texture, "txt_dec.", 284),
        };
        let weights = Weights::load(&client.configuration()?, role, prefix, observe, cancel)?;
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

    fn decode_prepared(
        &self,
        req: &DecodeRequest,
        inputs: Inputs,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<DecodeReport> {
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
                ..Progress::default()
            },
        };
        let start = Instant::now();
        observe(&report.progress);
        let mut step = |name: &str, n: Option<usize>| -> Result<()> {
            cancel.bail_if_cancelled()?;
            if let Some(n) = n {
                report.grid_counts.push(n);
            }
            report.progress.items_done += 1;
            report.progress.phase = format!("{:?} · {name}", req.target);
            report.progress.measure(start.elapsed());
            observe(&report.progress);
            Ok(())
        };
        let decoded = no_grad(|| self.run(req.target, latent, guide, &mut step, cancel))?;
        decoded.save(&mut report, cancel)?;
        report.progress.items_done += 1;
        report.progress.phase = format!("{:?} · saved", req.target);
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
        mut step: impl FnMut(&str, Option<usize>) -> Result<()>,
        cancel: &CancellationScope,
    ) -> Result<Decoded> {
        let layers = Layers {
            weights: &self.weights,
            cancel,
        };
        let projected = self.weights.linear(&latent.features, "from_latent", true)?;
        let mut group = State::new(latent.grid, projected, cancel)?;
        step("projection", None)?;
        for (level, count) in BLOCKS.into_iter().enumerate() {
            for block in 0..count {
                let name = format!("blocks.{level}.{block}");
                layers.residual(&mut group, &name)?;
                step(&name, None)?;
            }
            let key = format!("blocks.{level}.{count}");
            if target != DecodeTarget::Texture {
                guide.0.push(layers.predict(&group, &key)?);
            }
            let (next, picks) = group.grid.refine(&guide.0[level], cancel)?;
            if target == DecodeTarget::Cascade && level == 3 {
                // The final feature projection cannot affect the selected coordinates.
                // The next sampler consumes only the quantized occupancy mask.
                step("cascade coordinates", Some(next.xyz.len()))?;
                return Ok(Decoded::Cascade(next.cascade(cancel)?));
            }
            if level + 1 == BLOCKS.len() {
                let out = layers.finish(group, &key, &next, &picks)?;
                step(&format!("{}³ grid", next.side), Some(next.xyz.len()))?;
                return Self::finish(target, &next, &out, guide, cancel);
            }
            group = layers.expand(group, &key, next, &picks)?;
            step(
                &format!("{}³ grid", group.grid.side),
                Some(group.grid.xyz.len()),
            )?;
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
