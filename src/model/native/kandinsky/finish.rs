use super::super::cuda_pass::CudaPass;
use super::super::warp::Warp;
use super::FinishReport;
use super::FinishRequest;
use super::clean_mesh::CleanMesh;
use super::holes;
use super::orientation::orient;
use super::reduction::Reduction;
use super::surface::Surface;
use crate::file_io;
use crate::model::kandinsky::Component;
use crate::model::kandinsky::Flow;
use crate::sdk::Client;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::fs;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

/// Reduce a signed-distance surface to the requested glTF triangle budget.
///
/// # Errors
/// Rejects invalid indices, an unavailable device, an exceeded stage
/// memory envelope, cancellation and preexisting destinations.
pub fn finish(
    client: &Client,
    request: &FinishRequest<'_>,
    mut notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<FinishReport> {
    cancel.bail_if_cancelled()?;
    let started = Instant::now();
    let _lease = client.model_lease()?;
    let _grad = tch::no_grad_guard();
    tch::set_num_threads(1);
    ensure!(
        (1_000..=1_500_000).contains(&request.triangles),
        "Expected 1,000 to 1,500,000 triangles"
    );
    ensure!(
        !request.output.try_exists()?,
        "Select a new output directory"
    );
    ensure!(
        request
            .capture_round
            .is_none_or(|round| (1..=512).contains(&round)),
        "Choose a capture round from 1 to 512"
    );
    let input = Surface::from_files(request.surface, Flow::Detail, cancel)?;
    Reduction::check_budget(&input)?;
    let source_triangles = input.faces.size2()?.0;
    let pass = CudaPass::start_kandinsky(client, Component::Geometry, cancel)?;
    let mut trace = Vec::new();
    let kernel = Warp::open(cancel)?;
    let (holes, rounds, mut mesh) = {
        pass.before("Kandinsky3D reduction upload", cancel)?;
        let mut surface = input.upload()?;
        drop(input);
        notify(&Progress {
            phase: "Kandinsky3D boundary repair".into(),
            ..Progress::default()
        });
        let holes = holes::fill(&mut surface, &kernel, &pass, cancel)?;
        let reducer = Reduction {
            kernel: &kernel,
            pass: &pass,
            cancel,
            goal: i64::from(request.triangles),
            capture: request.capture_round.map(|round| (round, request.output)),
        };
        let rounds = reducer.simplify(
            &mut surface,
            &mut notify,
            (request.trace || request.capture_round.is_some()).then_some(&mut trace),
        )?;
        ensure!(
            request.capture_round.is_none_or(|wanted| wanted <= rounds),
            "Reduction ended after {rounds} rounds before reaching the requested snapshot"
        );
        pass.block(cancel)?;
        ensure!(
            surface.faces.size2()?.0 <= 2_000_000,
            "Reduction stalled at {} triangles",
            surface.faces.size2()?.0
        );
        (holes, rounds, CleanMesh::download(&surface, cancel)?)
    };
    pass.trim(cancel)?;
    notify(&Progress {
        phase: "Kandinsky3D disconnected surfaces and export cleanup".into(),
        ..Progress::default()
    });
    let cleanup = mesh.clean(cancel, |surface, report| {
        orient(surface, report, &kernel, &pass, &mut notify, cancel)
    })?;
    pass.block(cancel)?;
    kernel.close()?;
    let gpu = pass.finish("Kandinsky3D reduction and orientation".into(), cancel)?;
    let (vertices, faces, glb) = mesh.encode(cancel)?;
    fs::create_dir_all(request.output)?;
    let vertices = Surface::write_tensor(request.output, "vertices", &vertices, cancel)?;
    let faces = Surface::write_tensor(request.output, "faces", &faces, cancel)?;
    file_io::write_new(&request.output.join("geometry.glb"), &glb, cancel)?;
    Ok(FinishReport {
        source_triangles,
        requested_triangles: request.triangles,
        rounds,
        holes,
        cleanup,
        trace,
        vertices,
        faces,
        glb_sha256: file_io::digest(&glb, cancel)?,
        elapsed_ms: u64::try_from(started.elapsed().as_millis())?,
        gpu,
    })
}
