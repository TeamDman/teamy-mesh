use super::Cells;
use super::DEVICE;
use super::ISO;
use super::Marching;
use super::Point;
use super::Samples;
use super::audit;
use super::corners;
use super::host;
use super::neighbors;
use super::occupied;
use crate::model::native::kandinsky::marching::case_rows;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::array::from_fn;
use std::collections::BTreeMap;
use std::mem::swap;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

type Edge = (i32, i32);
type Vertex = (i32, [f32; 3]);

pub(super) struct Patch {
    vertices: BTreeMap<Edge, Vertex>,
    faces: Vec<[Edge; 3]>,
}

const ORDER: [usize; 8] = [2, 6, 4, 0, 3, 7, 5, 1];

#[expect(
    clippy::cast_possible_truncation,
    reason = "Store world coordinates rounded once to FP32 after double-precision interpolation."
)]
fn interpolate(a: Point, b: Point, lo: f32, hi: f32) -> [f32; 3] {
    let va = f64::from(lo);
    let vb = f64::from(hi);
    let fraction = if (va - vb).abs() > 1e-12 {
        ((va - f64::from(ISO)) / (va - vb)).clamp(0., 1.)
    } else {
        0.5
    };
    from_fn(|i| {
        let left = f64::from(a[i]) / 1024. - 1.;
        let right = f64::from(b[i]) / 1024. - 1.;
        (left + fraction * (right - left)) as f32
    })
}

impl Patch {
    pub(super) fn triangles(&self) -> usize {
        self.faces.len()
    }

    fn add(&mut self, p: Point, old: &Samples, fresh: &Samples, table: &[i64]) -> Result<()> {
        let xyz = corners(p);
        let mut values = [(0_i32, 0_f32); 8];
        let mut index = 0;
        for (i, j) in ORDER.into_iter().enumerate() {
            values[j] = *old
                .get(&xyz[j])
                .or_else(|| fresh.get(&xyz[j]))
                .ok_or_else(|| eyre!("Missing patch corner"))?;
            index |= usize::from(values[j].1 < ISO) << i;
        }
        let mut row = table[index].cast_unsigned();
        while row & 15 != 15 {
            let mut face = [(0, 0); 3];
            for key in &mut face {
                let edge = usize::try_from(row & 15)?;
                row >>= 4;
                let mut a = ORDER[if edge < 8 { edge } else { edge - 8 }];
                let mut b = ORDER[if edge < 8 {
                    ((edge + 1) & 3) + (edge & 4)
                } else {
                    edge - 4
                }];
                if values[a].0 > values[b].0 {
                    swap(&mut a, &mut b);
                }
                *key = (values[a].0, values[b].0);
                let axis = i32::try_from((a ^ b).trailing_zeros())?;
                self.vertices.entry(*key).or_insert_with(|| {
                    (axis, interpolate(xyz[a], xyz[b], values[a].1, values[b].1))
                });
            }
            self.faces.push(face);
        }
        Ok(())
    }

    pub(super) fn build(
        cells: &Cells,
        old: &Samples,
        fresh: &Samples,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut touching = Cells::new();
        let table = case_rows()?;
        let mut this = Self {
            vertices: BTreeMap::new(),
            faces: Vec::new(),
        };
        for &p in cells {
            cancel.bail_if_cancelled()?;
            this.add(p, old, fresh, &table)?;
            touching.extend(neighbors(p).filter(|&q| occupied(old, q)));
        }
        let added = this.faces.len();
        for &p in &touching {
            cancel.bail_if_cancelled()?;
            this.add(p, old, fresh, &table)?;
        }
        let points = this.vertices.values().map(|&(_, p)| p).collect::<Vec<_>>();
        let ids = this
            .vertices
            .keys()
            .enumerate()
            .map(|(i, &key)| (key, i))
            .collect::<BTreeMap<_, _>>();
        let faces = this
            .faces
            .iter()
            .map(|f| f.map(|k| ids[&k]))
            .collect::<Vec<_>>();
        audit::check(&points, &faces, added, cancel)?;
        this.faces.truncate(added);
        Ok(this)
    }

    // The original edge index ranks crossings by first endpoint, then by
    // second endpoint. Appended corner IDs are greater than all old ones.
    // Thus a new edge starts either at its vacant axis bit, after the last
    // axis of its old endpoint, or after all original edges.
    pub(super) fn insert(
        &self,
        mesh: &Marching,
        vertices: Tensor,
        faces: Tensor,
        start: i32,
        cancel: &CancellationScope,
    ) -> Result<(Tensor, Tensor)> {
        let n = vertices.size2()?.0;
        let mut ids = BTreeMap::new();
        let mut before = Vec::new();
        let mut added = Vec::new();
        let mut positions = Vec::new();
        let mut bits = Vec::new();
        for (&(a, b), &(axis, _)) in &self.vertices {
            let bit = if b < start {
                3 * a + axis
            } else {
                3 * (a.min(start - 1)) + 2
            };
            bits.push(bit);
        }
        let words = bits.iter().map(|v| v >> 5).collect::<Vec<_>>();
        let index = Tensor::f_from_slice(&words)?.f_to_device(DEVICE)?;
        let masks = host::<i32>(&mesh.edges.f_index_select(0, &index)?)?;
        let ranks = host::<i32>(&mesh.ranks.f_index_select(0, &index)?)?;
        for (i, (&edge, &(_, point))) in self.vertices.iter().enumerate() {
            if i.is_multiple_of(1024) {
                cancel.bail_if_cancelled()?;
            }
            let bit = 1_u32 << (bits[i] & 31);
            let mask = masks[i].cast_unsigned();
            let old = edge.1 < start;
            let keep = if old { bit - 1 } else { bit | (bit - 1) };
            let rank = ranks[i] - i32::try_from((mask & !keep).count_ones())?;
            let next = rank + i32::try_from(added.len())?;
            if !old || mask & bit == 0 {
                before.push(rank);
                positions.push(point);
                added.push(next);
            }
            ids.insert(edge, next);
        }
        ensure!(
            before.is_sorted() && before.iter().all(|&v| (0..=n).contains(&i64::from(v))),
            "Inconsistent edge insertion order"
        );
        let new_faces = self
            .faces
            .iter()
            .map(|f| f.map(|k| ids[&k]))
            .collect::<Vec<_>>();
        let extra = Tensor::f_from_slice(new_faces.as_flattened())?
            .f_view([-1, 3])?
            .f_to_device(DEVICE)?;
        if added.is_empty() {
            return Ok((vertices, Tensor::f_cat(&[faces, extra], 0)?));
        }
        let a = Tensor::f_arange(n, (Kind::Int, DEVICE))?;
        let slots = Tensor::f_from_slice(&before)?.f_to_device(DEVICE)?;
        let remap = a.f_add(&a.f_searchsorted(&slots, true, true, "right", None::<&Tensor>)?)?;
        let new_n = n + i64::try_from(added.len())?;
        let mut output = Tensor::f_empty([new_n, 3], (Kind::Float, DEVICE))?;
        let _ = output.f_index_copy_(0, &remap.f_to_kind(Kind::Int64)?, &vertices)?;
        let inserts = Tensor::f_from_slice(positions.as_flattened())?
            .f_view([-1, 3])?
            .f_to_device(DEVICE)?;
        let index = Tensor::f_from_slice(&added)?
            .f_to_device(DEVICE)?
            .f_to_kind(Kind::Int64)?;
        let _ = output.f_index_copy_(0, &index, &inserts)?;
        cancel.bail_if_cancelled()?;
        let transformed = remap
            .f_index_select(0, &faces.f_view([-1])?)?
            .f_view([-1, 3])?;
        let all = Tensor::f_cat(&[transformed, extra], 0)?;
        ensure!(
            all.f_min()?.f_int64_value(&[])? >= 0 && all.f_max()?.f_int64_value(&[])? < new_n,
            "Invalid patch indices"
        );
        Ok((output, all))
    }
}
