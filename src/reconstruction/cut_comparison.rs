use super::cut_network::CutNetwork;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Capacity sums use the graph named by the enclosing measurement.
/// Labels refer only to tetrahedra free to choose a side.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct CutComparison {
    pub nodes: usize,
    pub reference_source_cells: usize,
    pub native_source_cells: usize,
    pub changed_labels: usize,
    pub reference_cost: f64,
    pub native_cost: f64,
}
impl CutComparison {
    pub(super) fn measure(
        network: &CutNetwork<'_>,
        expected: &[bool],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let predicted = network.solve(cancel)?;
        ensure!(
            expected.len() == predicted.len(),
            "Different partition lengths"
        );
        Ok(Self {
            nodes: predicted.len(),
            reference_source_cells: expected.iter().filter(|&&v| v).count(),
            native_source_cells: predicted.iter().filter(|&&v| v).count(),
            changed_labels: expected
                .iter()
                .zip(&predicted)
                .filter(|(a, b)| a != b)
                .count(),
            reference_cost: network.cost(expected, cancel)?,
            native_cost: network.cost(&predicted, cancel)?,
        })
    }
}
