use super::AssemblySession;
use super::cell_region::CellRegion;
use super::surface::Surface;
use crate::reference::SolidObservation;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

/// Every neighbor is opposite its vertex, indexed from one with zero exterior.
/// Outer bounding sites, when present, follow the actual Delaunay samples.
#[derive(Clone, Copy)]
pub(super) struct TetDomain<'a> {
    pub(super) sites: &'a [[f64; 3]],
    pub(super) cells: &'a [[u32; 4]],
    pub(super) neighbors: &'a [[u32; 4]],
    pub(super) enclosing: Option<usize>,
}

const FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
#[expect(
    clippy::cast_possible_truncation,
    reason = "The mesh and distance index use float32 positions within the checked frame"
)]
fn narrow(v: f64) -> f32 {
    v as f32
}

impl<'a> From<&'a SolidObservation> for TetDomain<'a> {
    fn from(value: &'a SolidObservation) -> Self {
        Self {
            sites: &value.sites,
            cells: &value.cells,
            neighbors: &value.neighbors,
            enclosing: value.native_delaunay.then_some(value.samples),
        }
    }
}

impl TetDomain<'_> {
    pub(super) fn classify(
        self,
        source: &Surface,
        index: &AssemblySession,
        pitch: f32,
        mut report: impl FnMut(usize, CellRegion, f32),
        cancel: &CancellationScope,
    ) -> Result<Vec<CellRegion>> {
        let mut regions = Vec::with_capacity(self.cells.len());
        let cap = (pitch * 2.).powi(2);
        for (i, &cell) in self.cells.iter().enumerate() {
            if i.is_multiple_of(512) {
                cancel.bail_if_cancelled()?;
            }
            let corners = cell.map(|j| self.sites[j as usize]);
            let centroid = from_fn(|k| narrow(corners.iter().map(|p| p[k]).sum::<f64>() * 0.25));
            let distance = index
                .capped_distance2(source, centroid, cap, cancel)?
                .sqrt();
            let outer = match self.enclosing {
                Some(n) => cell.into_iter().any(|j| j as usize >= n),
                None => self.neighbors[i].contains(&0),
            };
            let region = CellRegion::new(distance < pitch * 0.95, outer);
            regions.push(region);
            report(i, region, distance);
        }
        cancel.bail_if_cancelled()?;
        Ok(regions)
    }

    pub(super) fn boundary(self, labels: &[bool], cancel: &CancellationScope) -> Result<Surface> {
        ensure!(
            labels.len() == self.cells.len(),
            "Wrong number of solid labels"
        );
        let mut faces = Vec::new();
        for (i, &cell) in self.cells.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if !labels[i] {
                continue;
            }
            for (side, &next) in self.neighbors[i].iter().enumerate() {
                if next != 0 && labels[next as usize - 1] {
                    continue;
                }
                let mut face = FACES[side].map(|j| cell[j]);
                let [a, b, c] = face.map(|j| self.sites[j as usize]);
                let d = self.sites[cell[side] as usize];
                let mut dot = 0.;
                for axis in 0..3 {
                    let left = (axis + 1) % 3;
                    let right = (axis + 2) % 3;
                    let cross = (b[left] - a[left]) * (c[right] - a[right])
                        - (b[right] - a[right]) * (c[left] - a[left]);
                    dot += cross * (d[axis] - a[axis]);
                }
                if dot > 0. {
                    face.swap(1, 2);
                }
                ensure!(faces.len() < 1_000_000, "Excessive cut boundary");
                faces.push(face);
            }
        }
        ensure!(!faces.is_empty(), "Partition contains no solid boundary");
        let mut points = Vec::with_capacity(self.sites.len());
        for (i, &site) in self.sites.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            points.push(site.map(narrow));
        }
        Ok(Surface { points, faces })
    }
}
