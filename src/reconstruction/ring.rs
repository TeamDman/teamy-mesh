use super::incidence::Incidence;
use super::surface::Surface;
use crate::asset::add;
use eyre::Result;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

/// Compact, sorted one-ring neighborhoods. Each unique edge contributes
/// exactly once in each direction per pass.
pub(super) struct Ring {
    pub(super) offsets: Vec<usize>,
    pub(super) adjacent: Vec<u32>,
}

impl Ring {
    pub(super) fn new(mesh: &Surface, cancel: &CancellationScope) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let incidence = Incidence::build(mesh, cancel)?;
        let mut adjacent = Vec::new();
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(mesh.points.len() + 1)?;
        adjacent.try_reserve_exact(mesh.faces.len() * 3)?;
        let mut one = Vec::new();
        for i in 0..mesh.points.len() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let id = u32::try_from(i)?;
            one.clear();
            for &face in incidence.incident(id) {
                for vertex in mesh.faces[face as usize] {
                    if vertex != id {
                        one.push(vertex);
                    }
                }
            }
            // First sum the high endpoints for edges with this low endpoint.
            // Then sum the low endpoints for edges with this high endpoint.
            one.sort_unstable_by_key(|&neighbor| (neighbor < id, neighbor));
            one.dedup();
            offsets.push(adjacent.len());
            adjacent.extend_from_slice(&one);
        }
        offsets.push(adjacent.len());
        Ok(Self { offsets, adjacent })
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Vertex degree is bounded by the four million vertex budget"
    )]
    pub(super) fn pass(
        &self,
        points: &[[f32; 3]],
        output: &mut [[f32; 3]],
        weight: f32,
        cancel: &CancellationScope,
    ) -> Result<()> {
        for (i, dst) in output.iter_mut().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let neighbors = &self.adjacent[self.offsets[i]..self.offsets[i + 1]];
            let p = points[i];
            if neighbors.is_empty() {
                *dst = p;
                continue;
            }
            let mut sum = [0.; 3];
            for &id in neighbors {
                sum = add(sum, points[id as usize]);
            }
            let degree = neighbors.len() as f32;
            *dst = from_fn(|k| p[k] + weight * (sum[k] / degree - p[k]));
        }
        Ok(())
    }
}
