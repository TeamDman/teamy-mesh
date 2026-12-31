use super::super::cuda_pass::CudaPass;
use super::super::warp::Warp;
use super::AnchorReport;
use super::AnchorRequest;
use super::anchor_grid::sample_indices;
use super::sampling::DRAW;
use super::surface::Surface;
use super::trace::Trace;
use crate::file_io;
use crate::model::kandinsky::Component;
use crate::model::kandinsky::Flow;
use crate::sdk::Client;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::time::Instant;
use tch::Cuda;
use tch::Kind;
use teamy_cancellation::CancellationScope;

/// Generate exactly 32,768 ordered detail anchors from a coarse mesh.
///
/// # Errors
/// Returns an error for invalid or incompatible input, insufficient space,
/// unavailable CUDA or a cancelled request.
pub fn anchors(
    client: &Client,
    request: &AnchorRequest<'_>,
    mut notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<AnchorReport> {
    cancel.bail_if_cancelled()?;
    let start = Instant::now();
    let _lease = client.model_lease()?;
    let _grad = tch::no_grad_guard();
    tch::set_num_threads(1);
    let mut trace = Trace::open(Some(request.output), request.compare, false)?;
    let input = Surface::from_files(request.surface, Flow::Coarse, cancel)?;
    let pass = CudaPass::start_kandinsky(client, Component::Geometry, cancel)?;
    let (occupied, preview) = {
        let kernel = Warp::open(cancel)?;
        pass.before("Kandinsky3D coarse normalization", cancel)?;
        let surface = input.upload()?;
        drop(input);
        let (v, shift, scale) = surface.normalize(&pass, cancel)?;
        trace.record("shift", &shift, true, cancel)?;
        trace.record("scale", &scale, true, cancel)?;
        notify(&Progress {
            phase: "Kandinsky3D surface voxelization".into(),
            ..Progress::default()
        });
        pass.before("Kandinsky3D anchor lattice", cancel)?;
        let rng = DRAW
            .lock()
            .map_err(|e| eyre::eyre!("Geometry random stream interrupted: {e}"))?;
        Cuda::manual_seed(u64::from(request.seed));
        let mask = surface.voxelize(&v, &kernel, &pass, cancel)?;
        pass.block(cancel)?;
        kernel.close()?;
        notify(&Progress {
            phase: "Kandinsky3D anchor selection".into(),
            ..Progress::default()
        });
        let (idx, n) = sample_indices(mask, &pass, cancel)?;
        let points = idx
            .f_to_kind(Kind::Float)?
            .f_add_scalar(0.5)?
            .f_div_scalar(64.)?
            .f_sub_scalar(1.)?
            .f_unsqueeze(0)?;
        ensure!(points.size() == [1, 32768, 3], "Unexpected anchor count");
        trace.record("anchors", &points, true, cancel)?;
        drop(rng);
        pass.monitor(cancel)?;
        let preview = if v.size2()?.0 <= 2_000_000 && surface.faces.size2()?.0 <= 2_000_000 {
            let data = Surface::geometry(&v, &surface.faces, cancel)?;
            file_io::write_new(&request.output.join("coarse.glb"), &data, cancel)?;
            Some(file_io::digest(&data, cancel)?)
        } else {
            None
        };
        (n, preview)
    };
    let gpu = pass.finish("Kandinsky3D anchor lattice".into(), cancel)?;
    Ok(AnchorReport {
        seed: request.seed,
        occupied,
        preview,
        elapsed_ms: u64::try_from(start.elapsed().as_millis())?,
        gpu,
        tensors: trace.rows,
    })
}
