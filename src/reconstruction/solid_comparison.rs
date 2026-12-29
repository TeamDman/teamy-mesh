use super::CutComparison;
use super::DelaunayComparison;
use super::cut_network::CutNetwork;
use super::shell_sites;
use super::tetrahedral_costs::TetrahedralCosts;
use crate::reference::SolidObservation;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Compare site selection, tetrahedral costs and graph cut separately.
/// This diagnostic consumes the observed tetrahedra and shell flags.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct SolidComparison {
    pub used_device_delaunay: bool,
    pub shell_points: usize,
    pub recorded_sites: usize,
    pub grouped_sites: usize,
    /// Distance to the jittered site in recorded order, if the counts match.
    pub max_site_component_delta: Option<f64>,
    /// Component comparisons after applying the seed-zero 4090 site jitter.
    pub changed_jitter_components: Option<usize>,
    pub max_jitter_delta: Option<f64>,
    pub cells: usize,
    pub delaunay: DelaunayComparison,
    pub shell_cells: usize,
    pub fixed_exterior_cells: usize,
    pub neighbor_differences: usize,
    pub capacity_words: usize,
    pub changed_capacity_words: usize,
    pub peak_capacity_delta: f64,
    pub captured_graph: CutComparison,
    pub rebuilt_graph: CutComparison,
}

impl SolidComparison {
    pub(super) fn measure(data: &SolidObservation, cancel: &CancellationScope) -> Result<Self> {
        let pitch = 131. / 16_384.;
        let grouped = shell_sites::group(&data.shell, pitch, |i, _| Ok(data.closest[i]), cancel)?;
        let jitter = shell_sites::perturb(&grouped, pitch, cancel)?;
        let mut count = 0;
        let mut peak = 0_f64;
        for (i, (&computed, &recorded)) in jitter
            .iter()
            .flatten()
            .zip(data.sites.iter().flatten())
            .enumerate()
        {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            count += usize::from(computed.to_bits() != recorded.to_bits());
            peak = peak.max((computed - recorded).abs());
        }
        let max_site_component_delta = (grouped.len() == data.samples).then(|| {
            grouped
                .iter()
                .flatten()
                .zip(data.sites.iter().flatten())
                .map(|(&a, &b)| (f64::from(a) - b).abs())
                .fold(0., f64::max)
        });
        let original: Vec<_> = data.terminals.iter().map(|&[_, _, v]| v != 0.).collect();
        let terminals: Vec<_> = data.terminals.iter().map(|&[a, b, _]| [a, b]).collect();
        let recorded = CutNetwork {
            links: &data.links,
            capacity: &data.capacity,
            terminals: &terminals,
        };
        let measured = CutComparison::measure(&recorded, &original, cancel)?;
        let costs = TetrahedralCosts::build(data, cancel)?;
        let rebuilt = CutComparison::measure(&costs.network(), &original, cancel)?;
        let mut changed = 0;
        let mut max_error = 0_f64;
        let expected = data
            .capacity
            .iter()
            .flatten()
            .chain(terminals.iter().flatten());
        let actual = costs
            .capacities
            .iter()
            .flatten()
            .chain(costs.terminals.iter().flatten());
        for (idx, (&a, &b)) in expected.zip(actual).enumerate() {
            if idx.is_multiple_of(16384) {
                cancel.bail_if_cancelled()?;
            }
            changed += usize::from(a.to_bits() != b.to_bits());
            max_error = max_error.max((f64::from(a) - f64::from(b)).abs());
        }
        Ok(Self {
            used_device_delaunay: data.native_delaunay,
            shell_points: data.shell.len(),
            recorded_sites: data.samples,
            grouped_sites: grouped.len(),
            max_site_component_delta,
            changed_jitter_components: (grouped.len() == data.samples).then_some(count),
            max_jitter_delta: (grouped.len() == data.samples).then_some(peak),
            cells: data.cells.len(),
            delaunay: DelaunayComparison::measure(data, cancel)?,
            shell_cells: data.flags.iter().filter(|v| v[0] != 0.).count(),
            fixed_exterior_cells: data
                .flags
                .iter()
                .filter(|v| v[0] == 0. && v[1] != 0.)
                .count(),
            neighbor_differences: data
                .links
                .iter()
                .flatten()
                .zip(costs.links.iter().flatten())
                .filter(|(a, b)| a != b)
                .count(),
            capacity_words: original.len() * 6,
            changed_capacity_words: changed,
            peak_capacity_delta: max_error,
            captured_graph: measured,
            rebuilt_graph: rebuilt,
        })
    }
}
