use super::field::Field;
use super::marching::Marching;
use super::repair_report::RepairReport;
use crate::model::native::cuda_pass::CudaPass;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::array::from_fn;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use tch::Device;
use tch::Tensor;
use tch::kind::Element;
use teamy_cancellation::CancellationScope;

mod audit;
mod classes;
mod cut;
mod magnitudes;
mod patch;
mod proposal;

type Point = [i32; 3];
type Samples = BTreeMap<Point, (i32, f32)>;
type Cells = BTreeSet<Point>;
type Signs = BTreeMap<Point, i8>;
const GRID: i32 = 2048;
const ISO: f32 = 0.2;
const DEVICE: Device = Device::Cuda(0);

fn corners(cell: Point) -> [Point; 8] {
    from_fn(|i| {
        [
            cell[0] + i32::from(i & 4 != 0),
            cell[1] + i32::from(i & 2 != 0),
            cell[2] + i32::from(i & 1 != 0),
        ]
    })
}

fn sign(value: f32) -> i8 {
    if value > ISO { 1 } else { -1 }
}

fn adjacent(cell: Point, d: i32) -> [Point; 6] {
    let [x, y, z] = cell;
    [
        [x + d, y, z],
        [x - d, y, z],
        [x, y + d, z],
        [x, y - d, z],
        [x, y, z + d],
        [x, y, z - d],
    ]
}

fn neighbors([x, y, z]: Point) -> impl Iterator<Item = Point> {
    ((x - 1).max(0)..=(x + 1).min(GRID - 1)).flat_map(move |a| {
        ((y - 1).max(0)..=(y + 1).min(GRID - 1))
            .flat_map(move |b| ((z - 1).max(0)..=(z + 1).min(GRID - 1)).map(move |c| [a, b, c]))
    })
}

// A 2x2x2 macrocell owns exactly one all-odd corner. No other
// macrocell can contribute it to the original sample lattice.
fn occupied(old: &Samples, p: Point) -> bool {
    old.contains_key(&p.map(|x| x | 1))
}

fn code([x, y, z]: Point) -> i64 {
    (i64::from(x) * 2049 + i64::from(y)) * 2049 + i64::from(z)
}

fn host<T: Element + Default + Copy>(values: &Tensor) -> Result<Vec<T>> {
    let mut v = vec![T::default(); values.numel()];
    values
        .f_to_device(Device::Cpu)?
        .f_contiguous()?
        .f_copy_data(&mut v, values.numel())?;
    Ok(v)
}

fn gather(
    field: &Field,
    keys: &[Point],
    mut hit: impl FnMut(Point, i32, f32),
    cancel: &CancellationScope,
) -> Result<()> {
    let codes = &field.lattice.codes;
    let n = codes.size1()?;
    for chunk in keys.chunks(65536) {
        cancel.bail_if_cancelled()?;
        let query = chunk.iter().copied().map(code).collect::<Vec<_>>();
        let values = Tensor::f_from_slice(&query)?.f_to_device(DEVICE)?;
        let ids = values
            .f_searchsorted(codes, true, false, "left", None::<&Tensor>)?
            .f_clamp_max(n - 1)?;
        let actual = host::<i64>(&codes.f_index_select(0, &ids)?)?;
        let sdf = host::<f32>(&field.sdf.f_index_select(0, &ids)?)?;
        let indices = host::<i32>(&ids)?;
        for (i, &point) in chunk.iter().enumerate() {
            if actual[i] == query[i] {
                ensure!(
                    sdf[i] != ISO && sdf[i].is_finite(),
                    "Unsupported field zero or invalid sample"
                );
                hit(point, indices[i], sdf[i]);
            }
        }
    }
    Ok(())
}

fn mixed(cells: &Cells, signs: &Signs, cancel: &CancellationScope) -> Result<Cells> {
    let mut selected = Cells::new();
    for (i, &p) in cells.iter().enumerate() {
        if i.is_multiple_of(1024) {
            cancel.bail_if_cancelled()?;
        }
        let mut sum = 0;
        for key in corners(p) {
            sum += i32::from(
                *signs
                    .get(&key)
                    .ok_or_else(|| eyre!("Missing corner sign"))?,
            );
        }
        if sum.abs() != 8 {
            selected.insert(p);
        }
    }
    Ok(selected)
}

pub(super) struct Completion<'a> {
    pub field: &'a Field,
    pub marching: &'a Marching,
    pub cancel: &'a CancellationScope,
    pub pass: &'a CudaPass,
}
impl Completion<'_> {
    pub(super) fn apply(
        &self,
        vertices: Tensor,
        faces: Tensor,
    ) -> Result<(Tensor, Tensor, RepairReport)> {
        let cancel = self.cancel;
        self.pass.before("Kandinsky3D sparse boundary", cancel)?;
        let (broad, old) = proposal::region(self, cancel)?;
        let initial = classes::Classes::build(&broad, &old, cancel)?;
        let predicted = initial.provisional(self.field, cancel)?;
        let narrow = mixed(&broad, &predicted, cancel)?;
        drop(predicted);
        self.pass.monitor(cancel)?;
        let exact = classes::Classes::build(&narrow, &old, cancel)?;
        let resolved = exact.solve(&narrow, &old, cancel)?;
        let active = mixed(&narrow, &resolved, cancel)?;
        ensure!(
            !active.is_empty() && active.len() <= 16_384,
            "No valid bounded sparse repair"
        );
        let start = i32::try_from(self.field.sdf.size1()?)?;
        let fresh = magnitudes::assign(&active, &old, &resolved, start, cancel)?;
        let mut report = RepairReport {
            candidates: broad.len(),
            narrowed: narrow.len(),
            cells: active.len(),
            corners: fresh.len(),
            triangles: 0,
        };
        self.pass.monitor(cancel)?;
        let patch = patch::Patch::build(&active, &old, &fresh, cancel)?;
        report.triangles = patch.triangles();
        self.pass.block(cancel)?;
        let (v, f) = patch.insert(self.marching, vertices, faces, start, cancel)?;
        self.pass.block(cancel)?;
        Ok((v, f, report))
    }
}
