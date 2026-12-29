use super::cell_region::CellRegion;
use super::cut_network::CutNetwork;
use super::tet_domain::TetDomain;
use crate::reference::SolidObservation;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

pub(super) struct TetrahedralCosts {
    pub(super) links: Vec<[u32; 4]>,
    pub(super) capacities: Vec<[f32; 4]>,
    pub(super) terminals: Vec<[f32; 2]>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Reference solves the cut on explicitly rounded float32 costs"
)]
fn cost(value: f64) -> f32 {
    value as f32
}

fn area(corners: [[f64; 3]; 4], opposite: usize) -> f64 {
    let [a, b, c] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]][opposite].map(|i| corners[i]);
    let first: [f64; 3] = from_fn(|i| b[i] - a[i]);
    let second: [f64; 3] = from_fn(|i| c[i] - a[i]);
    let mut length = 0.;
    for i in 0..3 {
        let left = (i + 1) % 3;
        let right = (i + 2) % 3;
        length += (first[left] * second[right] - first[right] * second[left]).powi(2);
    }
    length.sqrt() * 0.5
}
impl TetrahedralCosts {
    pub(super) fn network(&self) -> CutNetwork<'_> {
        CutNetwork {
            links: &self.links,
            capacity: &self.capacities,
            terminals: &self.terminals,
        }
    }

    pub(super) fn build(data: &SolidObservation, cancel: &CancellationScope) -> Result<Self> {
        let mut regions = Vec::with_capacity(data.cells.len());
        for (i, &[shell, outside, _, _]) in data.flags.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            regions.push(CellRegion::new(shell != 0., outside != 0.));
        }
        let costs = Self::derive(TetDomain::from(data), &regions, cancel)?;
        ensure!(
            costs.links.len() == data.links.len(),
            "Free region length differs"
        );
        Ok(costs)
    }
    pub(super) fn partition(
        domain: TetDomain<'_>,
        regions: &[CellRegion],
        cancel: &CancellationScope,
    ) -> Result<Vec<bool>> {
        let costs = Self::derive(domain, regions, cancel)?;
        let choices = if costs.links.is_empty() {
            Vec::new()
        } else {
            costs.network().solve(cancel)?
        };
        let mut selected = choices.into_iter();
        let mut labels = Vec::with_capacity(regions.len());
        for (id, &region) in regions.iter().enumerate() {
            if id.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            labels.push(match region {
                CellRegion::Shell => true,
                CellRegion::Hull => false,
                CellRegion::Free => selected
                    .next()
                    .ok_or_else(|| eyre!("Unassigned free cell"))?,
            });
        }
        ensure!(selected.next().is_none(), "Unexpected extra cut decisions");
        Ok(labels)
    }
    fn derive(
        data: TetDomain<'_>,
        regions: &[CellRegion],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            regions.len() == data.cells.len(),
            "Inconsistent number of tetrahedra"
        );
        let mut free = Vec::new();
        let mut rows = vec![0; data.cells.len()];
        for (id, &region) in regions.iter().enumerate() {
            if id.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if region == CellRegion::Free {
                free.push(id);
                rows[id] = u32::try_from(free.len())?;
            }
        }
        let mut output = Self {
            links: Vec::with_capacity(free.len()),
            capacities: Vec::with_capacity(free.len()),
            terminals: Vec::with_capacity(free.len()),
        };
        for (row, id) in free.into_iter().enumerate() {
            if row.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let points = data.cells[id].map(|v| data.sites[v as usize]);
            let mut neighbors = [0; 4];
            let mut capacity = [0.; 4];
            let mut source = 0.;
            let mut sink = 0.;
            for (slot, &edge) in data.neighbors[id].iter().enumerate() {
                if edge == 0 {
                    continue;
                }
                let next = edge as usize - 1;
                let face = area(points, slot);
                // A free cell is outside the thin shell. A cell sharing
                // that class costs (1 + fill) times the physical area.
                if regions[next] == CellRegion::Shell {
                    source += face;
                } else if rows[next] == 0 {
                    sink += face * 21.;
                } else {
                    neighbors[slot] = rows[next];
                    capacity[slot] = cost(face * 21.);
                }
            }
            output.links.push(neighbors);
            output.capacities.push(capacity);
            output.terminals.push([cost(source), cost(sink)]);
        }
        Ok(output)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn costs_use_the_face_opposite_the_adjacency_slot() {
        let points = [[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]];
        assert_eq!(area(points, 0).to_bits(), 3.5_f64.to_bits());
        assert_eq!(area(points, 1).to_bits(), 3_f64.to_bits());
        assert_eq!(area(points, 2).to_bits(), 1.5_f64.to_bits());
        assert_eq!(area(points, 3).to_bits(), 1_f64.to_bits());
    }
}
