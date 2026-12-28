use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Sparse stage overlap in XYZ mask order. Cells outside the intersection
/// are counted in the union and excluded from the numerical comparison.
#[derive(Clone, Debug, Facet, PartialEq)]
pub struct GridOverlap {
    pub side: usize,
    pub reference_cells: usize,
    pub native_cells: usize,
    pub shared_cells: usize,
    pub union_cells: usize,
    pub iou: f64,
    pub first_different_xyz: Option<[usize; 3]>,
}

pub(super) type Mapping = (GridOverlap, Vec<(usize, usize)>);
impl GridOverlap {
    pub(super) fn align(
        side: usize,
        a: &[u8],
        b: &[u8],
        cancel: &CancellationScope,
    ) -> Result<Mapping> {
        ensure!(
            matches!(side, 32 | 64) && a.len() == side.pow(3) && a.len() == b.len(),
            "Grid shape mismatch"
        );
        let mut reference_cells = 0;
        let mut native_cells = 0;
        let mut rows = Vec::new();
        let mut first_different_xyz = None;
        let limit = if side == 32 { 16000 } else { 32768 };
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            if i % 4096 == 0 {
                cancel.bail_if_cancelled()?;
            }
            ensure!(x <= 1 && y <= 1, "Expected a binary occupancy mask");
            if x != y && first_different_xyz.is_none() {
                first_different_xyz = Some([i / (side * side), i / side % side, i % side]);
            }
            if x == 1 && y == 1 {
                rows.push((reference_cells, native_cells));
            }
            reference_cells += usize::from(x);
            native_cells += usize::from(y);
            ensure!(
                reference_cells <= limit && native_cells <= limit,
                "Grid exceeds the synthetic token budget"
            );
        }
        let shared_cells = rows.len();
        let union_cells = reference_cells + native_cells - shared_cells;
        ensure!(shared_cells != 0, "Sparse grids have no common cells");
        let iou = f64::from(u32::try_from(shared_cells)?) / f64::from(u32::try_from(union_cells)?);
        Ok((
            Self {
                side,
                reference_cells,
                native_cells,
                shared_cells,
                union_cells,
                iou,
                first_different_xyz,
            },
            rows,
        ))
    }
}
