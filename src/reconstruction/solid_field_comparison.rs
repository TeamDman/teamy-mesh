use super::AssemblySession;
use super::ClosingComparison;
use super::cell_region::CellRegion;
use super::closing::Closing;
use super::solid_grid::SolidGrid;
use super::surface::Surface;
use super::tet_domain::TetDomain;
use super::tetrahedral_costs::TetrahedralCosts;
use crate::reference::SolidObservation;
use crate::sdk::Contour;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Use only recorded sites and adjacency as geometric inputs. Centroid
/// distances, terminal costs, labels, field signs and erosion are native.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct SolidFieldComparison {
    pub centroid_distance_cap: f32,
    pub centroid_peak: f32,
    pub changed_shell_labels: usize,
    pub changed_solid_labels: usize,
    pub boundary_triangles: usize,
    pub reconstruction: ClosingComparison,
}
impl SolidFieldComparison {
    pub(super) fn measure(
        data: &SolidObservation,
        source: &Surface,
        index: &AssemblySession,
        expected: &[f32],
        reference: &Surface,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let domain = TetDomain::from(data);
        let mut field = Closing::new(128)?;
        let centroid_distance_cap = field.pitch * 2.;
        let mut changed_shell_labels = 0;
        let mut centroid_peak = 0_f32;
        let regions = domain.classify(
            source,
            index,
            field.pitch,
            |i, region, distance| {
                let [shell, _, _, original] = data.flags[i];
                changed_shell_labels += usize::from((region == CellRegion::Shell) != (shell != 0.));
                centroid_peak =
                    centroid_peak.max((distance - original.min(centroid_distance_cap)).abs());
            },
            cancel,
        )?;
        let labels = TetrahedralCosts::partition(domain, &regions, cancel)?;
        let mut changed_solid_labels = 0;
        for (i, &solid) in labels.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            changed_solid_labels += usize::from((data.flags[i][2] != 0.) != solid);
        }
        let boundary = domain.boundary(&labels, cancel)?;
        let boundary_triangles = boundary.faces.len();
        field.distances(source, index, false, |_, _| {}, cancel)?;
        let grid = SolidGrid {
            source,
            index,
            boundary: &boundary,
            sites: domain.sites,
        }
        .close(128, field, |_, _| {}, cancel)?;
        let reconstruction =
            ClosingComparison::from_grid(&grid, Some(Contour::Solid), expected, reference, cancel)?;
        Ok(Self {
            centroid_distance_cap,
            centroid_peak,
            changed_shell_labels,
            changed_solid_labels,
            boundary_triangles,
            reconstruction,
        })
    }
}
