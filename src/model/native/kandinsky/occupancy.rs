use super::super::cuda_pass::CudaPass;
use super::super::warp::Warp;
use super::DecoderReport;
use super::DecoderRequest;
use super::TensorInfo;
use super::decoder::Decoder;
use super::parameters::Parameters;
use super::trace::Trace;
use crate::model::kandinsky::Component;
use crate::model::kandinsky::Flow;
use crate::model::kandinsky::coarse_positions;
use crate::sdk::Client;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

impl Decoder<'_> {
    pub(super) fn resolution(&self) -> i64 {
        match self.stage {
            Flow::Coarse => 64,
            Flow::Detail => 128,
        }
    }
    fn slab(&self, points: &Tensor, context: &(Tensor, Tensor)) -> Result<Tensor> {
        let root = "occ_decoder";
        let query = self.linear(&Self::features(points)?, "occ_decoder.coarse_pos", true)?;
        let decoded = self.cross(&format!("{root}.decoder"), &query, context)?;
        let output = self.linear(
            &self.centered(&decoded, "occ_decoder.occ_nrm")?,
            "occ_decoder.occ_out",
            true,
        )?;
        Ok(output
            .f_view([-1])?
            .f_to_kind(Kind::Float)?
            .f_div_scalar(50.)?
            .f_tanh()?
            .f_mul_scalar(50.)?)
    }
    pub(super) fn occupancy(
        &self,
        features: &Tensor,
        notify: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        self.pass.before("Kandinsky3D occupancy", cancel)?;
        let kv = self.context("occ_decoder.decoder", features)?;
        let side = self.resolution();
        let cells = side.pow(3);
        let options = (Kind::Int64, Device::Cuda(0));
        let started = Instant::now();
        let mut progress = Progress {
            phase: format!("Kandinsky3D {} occupancy", self.stage.name()),
            items_total: Some(u64::try_from(cells)?),
            eta_basis: EtaBasis::Items,
            ..Progress::default()
        };
        notify(&progress);
        // Preserve the exact XYZ order, z fastest. Keep the large cross
        // attention, FFN and normalization scratch within the stage budget.
        let mut slabs = Vec::new();
        for start in (0..cells).step_by(1 << 18) {
            self.pass.monitor(cancel)?;
            let end = (start + (1 << 18)).min(cells);
            let id = Tensor::f_arange_start(start, end, options)?;
            let x = id.f_floor_divide_scalar(side * side)?;
            let y = id.f_floor_divide_scalar(side)?.f_remainder(side)?;
            let z = id.f_remainder(side)?;
            let points = Tensor::f_stack(&[x, y, z], 1)?
                .f_to_kind(Kind::Float)?
                .f_add_scalar(0.5)?
                .f_div_scalar(side)?
                .f_mul_scalar(2.)?
                .f_sub_scalar(1.)?;
            slabs.push(self.slab(&points, &kv)?);
            self.pass.block(cancel)?;
            progress.items_done = u64::try_from(end)?;
            progress.measure(started.elapsed());
            notify(&progress);
        }
        let logits = Tensor::f_cat(&slabs, 0)?;
        ensure!(
            logits.size1()? == cells && logits.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Invalid occupancy output"
        );
        Ok(logits)
    }
}

impl DecoderRequest<'_> {
    fn read_inputs(&self, cancel: &CancellationScope) -> Result<(Tensor, Tensor)> {
        let [count, width] = self.stage.latent_shape();
        let (_, latent) = TensorInfo::read(
            self.latents,
            &format!("{}_latents", self.stage.name()),
            &[1, i64::try_from(count)?, i64::try_from(width)?],
            count * width,
            cancel,
        )?;
        let anchors = match self.stage {
            Flow::Coarse => {
                ensure!(
                    self.anchors.is_none(),
                    "Only the detail decoder accepts anchors"
                );
                Tensor::f_from_slice(coarse_positions().as_flattened())?.f_reshape([7471, 3])?
            }
            Flow::Detail => {
                let path = self
                    .anchors
                    .ok_or_else(|| eyre!("Detail requires --anchors"))?;
                let (_, points) =
                    TensorInfo::read(path, "anchors", &[1, 32768, 3], 32768 * 3, cancel)?;
                ensure!(
                    points.f_abs()?.f_max()?.f_double_value(&[])? <= 1.1,
                    "Out-of-bounds detail anchors"
                );
                points.f_select(0, 0)?
            }
        };
        Ok((latent.f_select(0, 0)?, anchors))
    }
}

fn weights(
    client: &Client,
    stage: Flow,
    notify: &mut impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<(Parameters, CudaPass, &'static str, i64)> {
    let (path, part, max_active) = match stage {
        Flow::Coarse => (
            "coarse_vae/diffusion_pytorch_model.safetensors",
            "anchors",
            800_000,
        ),
        Flow::Detail => ("vae/diffusion_pytorch_model.safetensors", "decode", 600_000),
    };
    let pass = CudaPass::start_kandinsky(client, Component::Geometry, cancel)?;
    let net = Parameters::geometry(&client.configuration()?, path, cancel, notify, &pass)?;
    Ok((net, pass, part, max_active))
}

/// Decode the full latent sequence and evaluate the learned occupancy field.
/// # Errors
/// Rejects invalid tensor pairs, a busy device, unsupported CUDA kernels,
/// insufficient capacity, empty occupancy or cancellation.
pub fn decode(
    client: &Client,
    request: &DecoderRequest<'_>,
    mut notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<DecoderReport> {
    cancel.bail_if_cancelled()?;
    let start = Instant::now();
    let _lease = client.model_lease()?;
    let _grad = tch::no_grad_guard();
    tch::set_num_threads(1);
    ensure!(
        request.levels <= Some(3)
            && (!request.field || request.levels == Some(3))
            && (!request.surface || request.field),
        "Field evaluation requires all three levels"
    );
    let stage = request.stage;
    let (latents, points) = request.read_inputs(cancel)?;
    let mut trace = Trace::open(Some(request.output), request.compare, request.trace)?;
    let (net, pass, part, max_active) = weights(client, stage, &mut notify, cancel)?;
    let (side, active, result) = {
        let decoder = Decoder {
            kernel: Warp::open(cancel)?,
            net,
            pass: &pass,
            stage,
        };
        let device = Device::Cuda(0);
        let features = decoder.decode_features(
            &latents.f_to_device(device)?,
            &points.f_to_device(device)?,
            cancel,
        )?;
        trace.sample(part, "decoder_features", &features, cancel)?;
        let logits = decoder.occupancy(&features, &mut notify, cancel)?;
        trace.record(
            &format!("{}_occupancy", stage.name()),
            &logits,
            true,
            cancel,
        )?;
        let active = logits.f_gt(0.)?.f_count_nonzero(None)?.f_int64_value(&[])?;
        ensure!(
            (4..=max_active).contains(&active),
            "Rejected {active} active voxels at the pinned occupancy threshold"
        );
        let side = decoder.resolution();
        let result = request.refine(
            &decoder,
            (&logits, &features),
            &mut trace,
            &mut notify,
            cancel,
        )?;
        decoder.kernel.close()?;
        (side, active, result)
    };
    let gpu = pass.finish(format!("Kandinsky3D {} decoder", stage.name()), cancel)?;
    Ok(DecoderReport {
        stage,
        side,
        active,
        refined: result.refined,
        feature_side: result.feature_side,
        feature_rows: result.feature_rows,
        queries: result.queries,
        field_sha256: result.field_sha256,
        surface: result.surface,
        elapsed_ms: u64::try_from(start.elapsed().as_millis())?,
        gpu,
        tensors: trace.rows,
    })
}
