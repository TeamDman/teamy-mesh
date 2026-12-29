use super::delaunay::Delaunay;
use crate::reference::SolidObservation;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::collections::HashSet;
use teamy_cancellation::CancellationScope;

/// Agreement is measured on canonical tetrahedron sets, after removing
/// any tetrahedron tied to auxiliary bounding sites. Cell order is irrelevant.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct DelaunayComparison {
    pub copied_outer_frame: bool,
    pub reference_interior: usize,
    pub native_interior: usize,
    pub shared_interior: usize,
    pub reference_only: usize,
    pub native_only: usize,
    pub reference_hull_faces: usize,
    pub native_hull_faces: usize,
}

fn interior(
    cells: &[[u32; 4]],
    neighbors: &[[u32; 4]],
    samples: usize,
    cancel: &CancellationScope,
) -> Result<(HashSet<[u32; 4]>, usize)> {
    let mut found = HashSet::with_capacity(cells.len());
    let mut faces = 0;
    let outer = |ids: [u32; 4]| ids.into_iter().any(|v| v as usize >= samples);
    for (i, &cell) in cells.iter().enumerate() {
        if i.is_multiple_of(2048) {
            cancel.bail_if_cancelled()?;
        }
        if outer(cell) {
            continue;
        }
        let mut ordered = cell;
        ordered.sort_unstable();
        ensure!(found.insert(ordered), "Duplicate tetrahedron");
        for &other in &neighbors[i] {
            faces += usize::from(other == 0 || outer(cells[other as usize - 1]));
        }
    }
    Ok((found, faces))
}

impl DelaunayComparison {
    pub(super) fn measure(data: &SolidObservation, cancel: &CancellationScope) -> Result<Self> {
        let frame = if data.native_delaunay && data.sites.len() == data.samples + 4 {
            Some(data.sites[data.samples..].try_into()?)
        } else {
            None
        };
        let mesh = Delaunay::build(&data.sites[..data.samples], frame, cancel)?;
        let reconstructed = mesh.domain();
        let (reference, reference_hull_faces) =
            interior(&data.cells, &data.neighbors, data.samples, cancel)?;
        let (native, native_hull_faces) = interior(
            reconstructed.cells,
            reconstructed.neighbors,
            data.samples,
            cancel,
        )?;
        let mut shared_interior = 0;
        for (i, cell) in reference.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            shared_interior += usize::from(native.contains(cell));
        }
        Ok(Self {
            copied_outer_frame: frame.is_some(),
            reference_interior: reference.len(),
            native_interior: native.len(),
            shared_interior,
            reference_only: reference.len() - shared_interior,
            native_only: native.len() - shared_interior,
            native_hull_faces,
            reference_hull_faces,
        })
    }
}
