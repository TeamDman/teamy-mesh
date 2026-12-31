//! Two-sided visibility votes after the final bounding-box filter.
mod allocation;
mod rays;
mod tree;
use super::super::cuda_pass::CudaPass;
use super::super::warp::Warp;
use super::CleanupReport;
use super::clean_mesh::CleanMesh;
use super::sampling::DRAW;
use crate::sdk::Progress;
use allocation::PAIRS;
use allocation::Samples;
use eyre::Result;
use eyre::ensure;
use rays::Rays;
use std::time::Instant;
use tch::Cuda;
use tch::Device;
use teamy_cancellation::CancellationScope;
use tree::Tree;

const GPU: Device = Device::Cuda(0);
const MARGIN: i64 = 32;

pub(super) fn orient(
    mesh: &mut CleanMesh,
    report: &mut CleanupReport,
    kernel: &Warp,
    pass: &CudaPass,
    mut notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<()> {
    let start = Instant::now();
    let mut progress = Progress {
        phase: "Kandinsky3D surface orientation".into(),
        items_total: Some(u64::try_from(PAIRS * 2)?),
        ..Progress::default()
    };
    notify(&progress);
    pass.before(&progress.phase, cancel)?;
    let tree = Tree::build(mesh, pass, cancel)?;
    let samples = Samples::prepare(mesh, &tree, pass, cancel)?;
    report.patches = samples.faces.len();
    let _rng = DRAW
        .lock()
        .map_err(|e| eyre::eyre!("Geometry random stream interrupted: {e}"))?;
    Cuda::manual_seed(42);
    for (i, &count) in samples.counts.iter().enumerate() {
        pass.monitor(cancel)?;
        let component = &samples.faces[i];
        let rays = Rays::sample(
            &tree,
            &samples.normals,
            component,
            &samples.weights[i],
            count,
        )?;
        let start_index = progress.items_done;
        let [positive, negative] = tree.votes(&rays, kernel, pass, cancel, |n| {
            progress.items_done = start_index + n;
            progress.measure(start.elapsed());
            notify(&progress);
        })?;
        ensure!(
            (0..=count).contains(&positive) && (0..=count).contains(&negative),
            "Invalid ray votes"
        );
        report.positive += u64::try_from(positive)?;
        report.negative += u64::try_from(negative)?;
        if negative > positive + MARGIN {
            report.reversed_patches += 1;
            let ids = Vec::<i64>::try_from(&component.f_to_device(Device::Cpu)?)?;
            report.reversed_faces += ids.len();
            for (j, id) in ids.into_iter().enumerate() {
                if j.is_multiple_of(4096) {
                    cancel.bail_if_cancelled()?;
                }
                mesh.faces[usize::try_from(id)?].swap(1, 2);
            }
        }
    }
    report.ray_pairs = progress.items_done / 2;
    Ok(())
}
