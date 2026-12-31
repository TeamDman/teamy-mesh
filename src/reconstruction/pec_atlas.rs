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

fn partition(mesh: &Surface, dense: bool, cancel: &CancellationScope) -> Result<Vec<Vec<usize>>> {
    let mut pec = Pec::new(mesh, cancel)?;
    if dense {
        pec.cluster(cancel)?;
    } else {
        pec.collapse(|_| {}, cancel)?;
    }
    let regions = pec.absorb(cancel)?;
    ensure!(
        regions <= 4096 * mesh.faces.len().div_ceil(400_000),
        "PEC reached the chart budget. Reduce the triangle count"
    );
    let limit = 4096 * mesh.faces.len().div_ceil(400_000);
    let mut work = vec![Vec::new(); regions];
    let smallest = if dense {
        let [lo, hi] = mesh.extents(cancel)?;
        let span = (0..3)
            .map(|k| f64::from(hi[k]) - f64::from(lo[k]))
            .fold(0., f64::max);
        ensure!(span > 1e-6, "Texture layout needs a nonzero surface extent");
        span * span * 1e-10
    } else {
        0.
    };
    for (id, chart) in pec.labels.into_iter().enumerate() {
        if id.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        // Keep negligible faces away from numerical collapse when f32 UV
        // coordinates inherit the scale of a larger neighboring triangle.
        if dense
            && super::stretch::area(mesh.faces[id].map(|v| mesh.points[v as usize].map(f64::from)))
                < smallest
        {
            ensure!(
                work.len() < limit,
                "Too many sub-texel faces for this texture"
            );
            work.push(vec![id]);
        } else {
            work[chart].push(id);
        }
    }
    work.retain(|region| !region.is_empty());
    Ok(work)
}

pub(super) fn parameterize(
    mesh: &Surface,
    size: u32,
    cancel: &CancellationScope,
) -> Result<(Vec<Coordinates>, UvReport)> {
    charts(mesh, size, false, cancel)
}

pub(super) fn charts(
    mesh: &Surface,
    size: u32,
    dense: bool,
    cancel: &CancellationScope,
) -> Result<(Vec<Coordinates>, UvReport)> {
    let mut work = partition(mesh, dense, cancel)?;
    let mut report = UvReport {
        regions: work.len(),
        ..UvReport::default()
    };
    let mut charts = Vec::with_capacity(work.len());
    let mut uv = vec![[[0.; 2]; 3]; mesh.faces.len()];
    // Larger Kandinsky surfaces use bounded spatial patches. TRELLIS.2
    // retains its original face, chart, solve and overlap budgets.
    let blocks = mesh.faces.len().div_ceil(400_000);
    let mut solve_budget = 64_000_000 * blocks;
    let mut pair_budget = 64_000_000 * blocks;
    while let Some(faces) = work.pop() {
        cancel.bail_if_cancelled()?;
        if blocks > 1 && faces.len() > 4096 {
            ensure!(
                report.regions + report.splits < 4096 * blocks,
                "Texture chart count exceeds the atlas budget"
            );
            work.extend(split(mesh, faces, cancel)?);
            report.splits += 1;
            continue;
        }
        if dense && faces.len() == 1 {
            let corners = mesh.faces[faces[0]].map(|v| mesh.points[v as usize]);
            let triangle = super::dense_charts::single(corners)?;
            charts.push(Chart::region(faces, vec![triangle], &mut uv));
            report.projected += 1;
            continue;
        }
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
                report.regions + report.splits < 4096 * blocks,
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
    if dense {
        let added = super::dense_pack::pack(&mut charts, &mut uv, size, &mut pair_budget, cancel)?;
        report.splits += added;
        report.projected += added;
        return Ok((uv, report));
    }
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
        ensure!(
            mesh.faces.len() <= 400_000,
            "PEC needs 1 to 400,000 triangles"
        );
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
