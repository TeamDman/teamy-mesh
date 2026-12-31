use super::Layout;
use super::Pixel;
use super::SIZE;
use super::raster::Raster;
use super::seam::Graph;
use eyre::Result;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use teamy_cancellation::CancellationScope;

#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "UVs are prevalidated and map to the closed texel domain"
)]
fn seed([u, v]: [f32; 2]) -> usize {
    let pos = |k: f64| (k * 2047.).round_ties_even() as usize;
    pos(1. - f64::from(v)) * SIZE + pos(f64::from(u))
}
impl Graph {
    // All costs are finite and non-negative. IEEE positive bits preserve
    // ordering and give the same tie-break on seed index as the reference.
    fn nearest(
        &self,
        mesh: &Layout,
        observed: &[bool],
        cancel: &CancellationScope,
    ) -> Result<Vec<usize>> {
        let mut dist = vec![(f64::INFINITY.to_bits(), usize::MAX); mesh.points.len()];
        let mut queue = BinaryHeap::new();
        for (i, &uv) in mesh.uv.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if observed[seed(uv)] {
                dist[i] = (0, i);
                queue.push(Reverse((0_u64, i, i)));
            }
        }
        let mut count = 0_usize;
        while let Some(Reverse((score, owner, v))) = queue.pop() {
            count += 1;
            if count.is_multiple_of(1024) {
                cancel.bail_if_cancelled()?;
            }
            if dist[v] != (score, owner) {
                continue;
            }
            for &(w, cost) in &self.neighbors[v] {
                let next = ((f64::from_bits(score) + cost).to_bits(), owner);
                if next < dist[w] {
                    dist[w] = next;
                    queue.push(Reverse((next.0, owner, w)));
                }
            }
        }
        Ok(dist
            .into_iter()
            .map(|(_, v)| if v == usize::MAX { v } else { seed(mesh.uv[v]) })
            .collect())
    }
    #[expect(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "Only rasterized triangle indices and clipped byte values are converted"
    )]
    pub(super) fn fill(
        &self,
        mesh: &Layout,
        field: &Raster,
        pixels: &mut [Pixel],
        fixed: &mut [bool],
        observed: &[bool],
        cancel: &CancellationScope,
    ) -> Result<(usize, usize)> {
        let source = self.nearest(mesh, observed, cancel)?;
        let reachable = source.iter().filter(|&&s| s != usize::MAX).count();
        let mut filled = 0;
        for (p, &id) in field.faces.iter().enumerate() {
            if p.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if id < 0 || fixed[p] {
                continue;
            }
            let ids = mesh.faces[id as usize].map(|v| source[v as usize]);
            if ids.contains(&usize::MAX) {
                continue;
            }
            let weights = field.weights[p];
            let color = ids.map(|i| pixels[i]);
            for channel in 0..5 {
                let mut value = 0.;
                for i in 0..3 {
                    value += (f32::from(color[i][channel]) / 255.) * weights[i];
                }
                pixels[p][channel] = (value * 255.).clamp(0., 255.) as u8;
            }
            fixed[p] = true;
            filled += 1;
        }
        Ok((reachable, filled))
    }
}
