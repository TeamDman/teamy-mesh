use super::Layout;
use super::geometry::Point;
use super::geometry::face;
use super::geometry::norm;
use super::geometry::scalar;
use super::geometry::subtract;
use eyre::Result;
use eyre::ensure;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use teamy_cancellation::CancellationScope;

#[derive(Clone, Copy)]
struct Record {
    face: usize,
    ends: [usize; 2],
}

pub(super) struct Graph {
    pub(super) neighbors: Vec<Vec<(usize, f64)>>,
    pub(super) seams: usize,
}

fn sorted<T: Ord>([a, b]: [T; 2]) -> [T; 2] {
    if a <= b { [a, b] } else { [b, a] }
}

pub(super) fn edges([a, b, c]: [u32; 3]) -> [[usize; 2]; 3] {
    let [a, b, c] = [a, b, c].map(|v| v as usize);
    [[a, b], [b, c], [c, a]]
}

fn median(values: &mut [f64]) -> f64 {
    let index = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    let (left, q, _) = values.select_nth_unstable_by(index, f64::total_cmp);
    if even {
        f64::midpoint(*q, left.iter().copied().fold(0., f64::max))
    } else {
        *q
    }
}

struct Shape {
    points: Vec<Point>,
    normals: Vec<Point>,
    scale: f64,
    typical: f64,
}
impl Shape {
    fn new(mesh: &Layout, cancel: &CancellationScope) -> Result<Self> {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let mut points = Vec::with_capacity(mesh.points.len());
        for (i, v) in mesh.points.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let xyz = v.map(f64::from);
            for k in 0..3 {
                min[k] = min[k].min(xyz[k]);
                max[k] = max[k].max(xyz[k]);
            }
            points.push(xyz);
        }
        let scale = (norm(subtract(max, min)) * 1e-6).max(1e-12);
        let mut lengths = Vec::with_capacity(mesh.faces.len() * 3);
        let mut normals = Vec::with_capacity(mesh.faces.len());
        for (i, &f) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            normals.push(face(f.map(|v| points[v as usize])));
            for [a, b] in edges(f) {
                let d = norm(subtract(points[a], points[b]));
                if d > 1e-12 {
                    lengths.push(d);
                }
            }
        }
        ensure!(!lengths.is_empty(), "No usable texture edges");
        Ok(Self {
            points,
            normals,
            scale,
            typical: median(&mut lengths),
        })
    }
    fn penalty(&self, a: usize, b: usize) -> f64 {
        1.5 * (1. - scalar(self.normals[a], self.normals[b]).clamp(-1., 1.))
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Quantized position keys are bounded by the validated coordinate and tolerance limits"
    )]
    fn key(&self, index: usize) -> [i64; 3] {
        self.points[index].map(|x| (x / self.scale).round_ties_even() as i64)
    }
    fn seam(&self, first: Record, second: Record) -> Option<[[usize; 2]; 2]> {
        if first.face == second.face || sorted(first.ends) == sorted(second.ends) {
            return None;
        }
        let [v0, v1] = first.ends;
        let [u0, u1] = second.ends;
        if (self.key(v0) <= self.key(v1)) == (self.key(u0) <= self.key(u1)) {
            return None;
        }
        let pair = |i: usize, j: usize| norm(subtract(self.points[i], self.points[j]));
        let same = pair(v0, u0).max(pair(v1, u1));
        let cross = pair(v0, u1).max(pair(v1, u0));
        if same.min(cross) > self.scale {
            return None;
        }
        Some(if same <= cross {
            [[v0, u0], [v1, u1]]
        } else {
            [[v0, u1], [v1, u0]]
        })
    }
    fn seam_records(&self, mesh: &Layout, cancel: &CancellationScope) -> Result<Vec<[Record; 2]>> {
        let mut groups = HashMap::new();
        for (i, &f) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for ends in edges(f) {
                let key = sorted(ends.map(|v| self.key(v)));
                let row = Record { face: i, ends };
                let v = groups.entry(key).or_insert([None, None]);
                if v[0].is_none() {
                    v[0] = Some(row);
                } else if v[1].is_none() {
                    v[1] = Some(row);
                } else {
                    v[0] = Some(row);
                    v[1] = Some(row);
                }
            }
        }
        Ok(groups
            .into_values()
            .filter_map(|v| match v {
                [Some(a), Some(b)] if a.face != b.face && sorted(a.ends) != sorted(b.ends) => {
                    Some([a, b])
                }
                _ => None,
            })
            .collect())
    }
}

impl Graph {
    pub(super) fn new(mesh: &Layout, cancel: &CancellationScope) -> Result<Self> {
        let shape = Shape::new(mesh, cancel)?;
        let records = shape.seam_records(mesh, cancel)?;
        let mut incidents = HashMap::<_, Vec<usize>>::new();
        for (i, &f) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for pair in edges(f) {
                let list = incidents.entry(sorted(pair)).or_default();
                ensure!(list.len() < 64, "Invalid edge fan in texture graph");
                list.push(i);
            }
        }
        let mut costs = HashMap::with_capacity(incidents.len());
        for (index, ([a, b], faces)) in incidents.into_iter().enumerate() {
            if index.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let length = norm(subtract(shape.points[a], shape.points[b])) / shape.typical;
            let mut penalty = 0_f64;
            for (i, &f) in faces.iter().enumerate() {
                for &g in &faces[i + 1..] {
                    penalty = penalty.max(shape.penalty(f, g));
                }
            }
            costs.insert([a, b], (length.max(1e-4) + penalty, false));
        }
        for (i, [first, second]) in records.into_iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if let Some(links) = shape.seam(first, second) {
                let cost = 1. + shape.penalty(first.face, second.face);
                for edge in links {
                    match costs.entry(sorted(edge)) {
                        Entry::Occupied(mut v) => {
                            if cost < v.get().0 {
                                v.insert((cost, true));
                            }
                        }
                        Entry::Vacant(v) => {
                            v.insert((cost, true));
                        }
                    }
                }
            }
        }
        let mut neighbors = vec![Vec::new(); mesh.points.len()];
        let mut seams = 0;
        for (i, ([a, b], (cost, seam))) in costs.into_iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if a != b {
                neighbors[a].push((b, cost));
                neighbors[b].push((a, cost));
                seams += usize::from(seam);
            }
        }
        Ok(Self { neighbors, seams })
    }
}
