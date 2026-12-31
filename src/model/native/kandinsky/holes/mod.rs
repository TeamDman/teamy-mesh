//! Close singleton boundary cycles before QEM. Only the small boundary
//! leaves the GPU. The original surface ordering is preserved.
mod boundary;
mod caps;
mod plane;
mod projected;
#[cfg(test)]
mod tests;
mod walk;

use super::super::cuda_pass::CudaPass;
use super::super::warp::Warp;
use super::HoleReport;
use super::incidence::Incidence;
use super::surface::Surface;
use boundary::Boundary;
use caps::Cap;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

fn append(
    mesh: &mut Surface,
    extra: &[[f32; 3]],
    caps: &[[i32; 3]],
    cancel: &CancellationScope,
) -> Result<()> {
    cancel.bail_if_cancelled()?;
    if !extra.is_empty() {
        let points = Tensor::f_from_slice(extra.as_flattened())?
            .f_view([-1, 3])?
            .f_to_device(Device::Cuda(0))?;
        mesh.vertices = Tensor::f_cat(&[&mesh.vertices, &points], 0)?;
    }
    if !caps.is_empty() {
        let triangles = Tensor::f_from_slice(caps.as_flattened())?
            .f_view([-1, 3])?
            .f_to_device(Device::Cuda(0))?;
        mesh.faces = Tensor::f_cat(&[&mesh.faces, &triangles], 0)?;
    }
    Ok(())
}

pub(super) fn fill(
    mesh: &mut Surface,
    kernel: &Warp,
    pass: &CudaPass,
    cancel: &CancellationScope,
) -> Result<HoleReport> {
    pass.monitor(cancel)?;
    let incident = Incidence::new(mesh, kernel, cancel)?;
    let boundary = incident.boundary(mesh, kernel, cancel)?;
    pass.block(cancel)?;
    let cycles = walk::cycles(&boundary, cancel)?;
    let mut report = HoleReport {
        boundary_edges: boundary.len(),
        unresolved_edges: boundary.len(),
        cycles: cycles.len(),
        ..HoleReport::default()
    };
    if cycles.is_empty() {
        return Ok(report);
    }
    let mut region = Boundary::read(mesh, &incident, &cycles, pass, cancel)?;
    drop(incident);
    let n = mesh.vertices.size2()?.0;
    let mut caps = Vec::new();
    let mut extra = Vec::new();
    for ring in cycles {
        pass.monitor(cancel)?;
        let points = region.positions(&ring, cancel)?;
        let Some(cap) = caps::select(&points, cancel, |item| region.reserve(&ring, item, cancel))?
        else {
            continue;
        };
        let local = match cap {
            Cap::Projected(faces) => {
                report.projected += 1;
                faces
            }
            Cap::Balanced(faces) => {
                report.balanced += 1;
                faces
            }
            Cap::Fan(p) => {
                let id = i32::try_from(n + i64::try_from(extra.len())?)?;
                for (i, &a) in ring.iter().enumerate() {
                    if i.is_multiple_of(4096) {
                        cancel.bail_if_cancelled()?;
                    }
                    caps.push([ring[(i + 1) % ring.len()], a, id]);
                }
                extra.push(p);
                report.fans += 1;
                vec![]
            }
        };
        for (i, tri) in local.into_iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            caps.push(tri.map(|id| ring[id]));
        }
        report.unresolved_edges -= ring.len();
    }
    ensure!(
        n + i64::try_from(extra.len())? <= 30_000_000
            && mesh.faces.size2()?.0 + i64::try_from(caps.len())? <= 60_000_000,
        "Oversized repaired surface"
    );
    append(mesh, &extra, &caps, cancel)?;
    report.added_triangles = caps.len();
    pass.block(cancel)?;
    Ok(report)
}
