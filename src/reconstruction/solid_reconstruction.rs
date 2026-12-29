use super::AssemblySession;
use super::SolidReport;
use super::cell_region::CellRegion;
use super::closing::Closing;
use super::delaunay::Delaunay;
use super::dual::Dual;
use super::shell_sites;
use super::solid_grid::SolidGrid;
use super::surface::Surface;
use super::tetrahedral_costs::TetrahedralCosts;
use crate::sdk::Progress;
use eyre::Result;
use teamy_cancellation::CancellationScope;

impl Closing {
    /// Independent reconstruction. All sites come from the source distance
    /// field. No trace, occupancy template, device or reference mesh is read.
    pub(super) fn solid(
        source: &Surface,
        index: &AssemblySession,
        resolution: u32,
        report: impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<(Self, SolidReport)> {
        Self::reconstruct_solid(source, index, resolution, report, |_, _| Ok(()), cancel)
    }

    pub(super) fn reconstruct_solid(
        source: &Surface,
        index: &AssemblySession,
        resolution: u32,
        mut report: impl FnMut(&mut Progress, &str),
        observe: impl FnOnce(&[[f32; 3]], &[[f64; 3]]) -> Result<()>,
        cancel: &CancellationScope,
    ) -> Result<(Self, SolidReport)> {
        let mut field = Self::new(resolution)?;
        field.device_order = index.centroids.is_some();
        field.distances(source, index, false, &mut report, cancel)?;
        report(&mut Progress::default(), "Sampling shell directions");
        let shell = Dual::shell(
            field.device_order,
            field.axis.len(),
            |i| field.values[i] - field.pitch,
            |coord| coord.map(|v| (v / field.resolution - 0.5) * field.scale),
            cancel,
        )?;
        let grouped = shell_sites::group(
            &shell,
            field.pitch,
            |_, p| index.on_surface(source, p, cancel),
            cancel,
        )?;
        let shell_points = shell.len();
        let samples = shell_sites::perturb(&grouped, field.pitch, cancel)?;
        observe(&shell, &samples)?;
        drop(shell);
        report(&mut Progress::default(), "Building Delaunay cells");
        let tetrahedra = Delaunay::build(&samples, None, cancel)?;
        let domain = tetrahedra.domain();
        report(&mut Progress::default(), "Measuring cell distances");
        let regions = domain.classify(source, index, field.pitch, |_, _, _| {}, cancel)?;
        report(&mut Progress::default(), "Solving the solid graph cut");
        let labels = TetrahedralCosts::partition(domain, &regions, cancel)?;
        let boundary = domain.boundary(&labels, cancel)?;
        let mut summary = SolidReport {
            shell_points,
            sites: samples.len(),
            tetrahedra: domain.cells.len(),
            shell_cells: 0,
            exterior_cells: 0,
            free_cells: 0,
            solid_cells: 0,
            boundary_triangles: boundary.faces.len(),
        };
        for (i, &region) in regions.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            match region {
                CellRegion::Shell => summary.shell_cells += 1,
                CellRegion::Hull => summary.exterior_cells += 1,
                CellRegion::Free => summary.free_cells += 1,
            }
            summary.solid_cells += usize::from(labels[i]);
        }
        let signed = SolidGrid {
            source,
            index,
            boundary: &boundary,
            sites: domain.sites,
        }
        .close(resolution, field, report, cancel)?;
        Ok((signed, summary))
    }
}
