use super::UvReport;
use super::atlas::Atlas;
use super::chart::Chart;
use super::pec::Pec;
use super::projection::Projection;
use super::surface::Surface;
use super::texel_grid::TexelGrid;
use super::uv_layout::Coordinates;
use super::uv_layout::split;
use super::uv_patch::UvPatch;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

fn partition(mesh: &Surface, cancel: &CancellationScope) -> Result<Vec<Vec<usize>>> {
    let mut pec = Pec::new(mesh, cancel)?;
    pec.collapse(|_| {}, cancel)?;
    let regions = pec.absorb(cancel)?;
    ensure!(
        regions <= 4096,
        "PEC exceeded 4,096 charts. Reduce the triangle count or use the standard atlas"
    );
    let mut work = vec![Vec::new(); regions];
    for (id, chart) in pec.labels.into_iter().enumerate() {
        if id.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        work[chart].push(id);
    }
    Ok(work)
}

pub(super) fn parameterize(
    mesh: &Surface,
    size: u32,
    cancel: &CancellationScope,
) -> Result<(Vec<Coordinates>, UvReport)> {
    let mut work = partition(mesh, cancel)?;
    let mut report = UvReport {
        regions: work.len(),
        ..UvReport::default()
    };
    let mut charts = Vec::with_capacity(work.len());
    let mut uv = vec![[[0.; 2]; 3]; mesh.faces.len()];
    let mut solve_budget = 64_000_000;
    let mut pair_budget = 64_000_000;
    while let Some(faces) = work.pop() {
        cancel.bail_if_cancelled()?;
        let mut patch = UvPatch::project(mesh, &faces, cancel)?;
        let mut plan = patch.layout(&mut pair_budget, cancel)?;
        if plan.is_some() {
            report.projected += 1;
        } else if patch.conform(&mut solve_budget, cancel)? {
            plan = patch.layout(&mut pair_budget, cancel)?;
            if plan.is_some() {
                report.conformal += 1;
            }
        }
        if let Some(points) = plan {
            charts.push(Chart::region(faces, points, &mut uv));
        } else {
            ensure!(
                report.regions + report.splits < 4096,
                "Too many PEC subdivisions. Reduce the triangle count or use the standard atlas"
            );
            work.extend(split(mesh, faces, cancel)?);
            report.splits += 1;
        }
    }
    ensure!(
        charts.len() == report.conformal + report.projected
            && charts.len() == report.regions + report.splits,
        "Incomplete PEC chart assignment"
    );
    ensure!(
        Chart::pack(&mut charts, size, cancel)?,
        "PEC charts need a larger texture or fewer triangles"
    );
    let dimension = f32::from(u16::try_from(size)?);
    for chart in charts {
        chart.place(&mut uv, dimension, &mut pair_budget, cancel)?;
    }
    Ok((uv, report))
}

impl Atlas {
    pub(super) fn pec(
        mesh: &Surface,
        projection: &Projection<'_>,
        size: u32,
        report: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let (uv, mut stats) = parameterize(mesh, size, cancel)?;
        let dimension = usize::try_from(size)?;
        let mut grid = TexelGrid::new(dimension, dimension)?;
        let faces = mesh
            .faces
            .iter()
            .zip(&uv)
            .map(|(face, &texture)| (texture, face.map(|id| mesh.points[id as usize])));
        let covered =
            grid.project_faces(faces, |p| projection.sample(p, cancel), report, cancel)?;
        grid.fill(cancel)?;
        stats.covered_texels = covered;
        stats.filled_texels = dimension * dimension - covered;
        let [color, packed] = grid.maps(cancel)?;
        Ok(Self {
            charts: stats.projected + stats.conformal,
            report: Some(stats),
            texel_budget: 0,
            uv,
            color,
            packed,
        })
    }
}
