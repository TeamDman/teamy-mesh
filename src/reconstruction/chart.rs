use super::surface::Surface;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::sub;
use eyre::Result;
use std::array::from_fn;
use std::collections::HashMap;
use std::collections::VecDeque;
use teamy_cancellation::CancellationScope;

/// Adjacent triangles with a consistent, non-overlapping orthographic projection.
pub(super) struct Chart {
    pub(super) faces: Vec<usize>,
    pub(super) axes: [usize; 2],
    pub(super) low: [f32; 2],
    pub(super) high: [f32; 2],
    pub(super) corner: [u32; 2],
    pub(super) size: [u32; 2],
}

fn links(mesh: &Surface, cancel: &CancellationScope) -> Result<Vec<[usize; 3]>> {
    let mut edges = HashMap::new();
    let mut adjacent = vec![[usize::MAX; 3]; mesh.faces.len()];
    for (i, &[a, b, c]) in mesh.faces.iter().enumerate() {
        if i.is_multiple_of(2048) {
            cancel.bail_if_cancelled()?;
        }
        for (slot, [from, to]) in [[a, b], [b, c], [c, a]].into_iter().enumerate() {
            if let Some((id, prior)) = edges.remove(&(to, from)) {
                adjacent[i][slot] = id;
                adjacent[id][prior] = i;
            } else {
                edges.insert((from, to), (i, slot));
            }
        }
    }
    Ok(adjacent)
}

pub(super) fn separated(first: [[f32; 2]; 3], second: [[f32; 2]; 3]) -> bool {
    for i in 0..3 {
        let [ax, ay] = first[i].map(f64::from);
        let [bx, by] = first[(i + 1) % 3].map(f64::from);
        if second.iter().all(|&point| {
            let [px, py] = point.map(f64::from);
            (bx - ax) * (py - ay) <= (by - ay) * (px - ax)
        }) {
            return true;
        }
    }
    false
}

fn face_normals(mesh: &Surface, cancel: &CancellationScope) -> Result<Vec<[f32; 3]>> {
    let mut output = Vec::with_capacity(mesh.faces.len());
    for (i, face) in mesh.faces.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let [a, b, c] = face.map(|id| mesh.points[id as usize]);
        output.push(cross(sub(b, a), sub(c, a)));
    }
    Ok(output)
}
impl Chart {
    fn from_seed(normal: [f32; 3]) -> (Self, usize, f32) {
        let axis = (1..3).fold(0, |a, b| {
            if normal[b].abs() > normal[a].abs() {
                b
            } else {
                a
            }
        });
        let sign = normal[axis].signum();
        let mut dimensions = [(axis + 1) % 3, (axis + 2) % 3];
        if sign < 0. {
            dimensions.reverse();
        }
        let chart = Self {
            faces: vec![],
            axes: dimensions,
            low: [f32::INFINITY; 2],
            high: [f32::NEG_INFINITY; 2],
            corner: [0; 2],
            size: [0; 2],
        };
        (chart, axis, sign)
    }
    pub(super) fn planar(&self, mesh: &Surface, id: usize) -> [[f32; 2]; 3] {
        mesh.faces[id].map(|v| self.axes.map(|axis| mesh.points[v as usize][axis]))
    }

    /// Each connected region grows across edges in a single orientation. A 2D grid
    /// rejects folds before adding faces. Fall back to per-face islands on pathological
    /// overlap or excessive chart counts instead of allowing unbounded packing time.
    #[expect(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "Chart grid dimensions range from 8 to 256"
    )]
    pub(super) fn partition(
        mesh: &Surface,
        cancel: &CancellationScope,
    ) -> Result<Option<Vec<Self>>> {
        let [low, high] = mesh.bounds(cancel)?;
        let adjacent = links(mesh, cancel)?;
        let count = mesh.faces.len();
        let normals = face_normals(mesh, cancel)?;
        let areas: Vec<_> = normals.iter().map(|&n| dot(n, n)).collect();
        let mut order: Vec<_> = (0..count).collect();
        order.sort_unstable_by(|&left, &right| {
            areas[right].total_cmp(&areas[left]).then(left.cmp(&right))
        });
        let mut used = vec![false; count];
        let mut attempted = vec![usize::MAX; count];
        let mut checked = vec![usize::MAX; count];
        let side = (count.isqrt() / 2).clamp(8, 256);
        let mut grid = vec![Vec::new(); side * side];
        let mut occupied = Vec::new();
        let mut budget = 20_000_000_usize;
        let mut charts = Vec::new();
        for seed in order {
            if used[seed] {
                continue;
            }
            if charts.len() >= 4096 {
                return Ok(None);
            }
            let (mut chart, axis, sign) = Self::from_seed(normals[seed]);
            let planar_axes = chart.axes;
            let grid_id = |p: [f32; 2]| -> [usize; 2] {
                from_fn(|i| {
                    let k = planar_axes[i];
                    (((p[i] - low[k]) / (high[k] - low[k]) * side as f32) as usize).min(side - 1)
                })
            };
            let mut queue = VecDeque::from([seed]);
            while let Some(id) = queue.pop_front() {
                if used[id] || attempted[id] == seed {
                    continue;
                }
                attempted[id] = seed;
                if chart.faces.len().is_multiple_of(1024) {
                    cancel.bail_if_cancelled()?;
                }
                let component = sign * normals[id][axis];
                if component <= 0. || component * component < 0.21 * areas[id] {
                    continue;
                }
                let triangle = chart.planar(mesh, id);
                let lo = from_fn(|i| triangle[0][i].min(triangle[1][i]).min(triangle[2][i]));
                let hi = from_fn(|i| triangle[0][i].max(triangle[1][i]).max(triangle[2][i]));
                let [x0, y0] = grid_id(lo);
                let [x1, y1] = grid_id(hi);
                let cells = || (x0..=x1).flat_map(|x| (y0..=y1).map(move |y| x * side + y));
                let mut overlaps = false;
                'cell: for k in cells() {
                    if budget <= grid[k].len() + 1 {
                        return Ok(None);
                    }
                    budget -= grid[k].len() + 1;
                    for &other in &grid[k] {
                        if checked[other] == id {
                            continue;
                        }
                        checked[other] = id;
                        let prior = chart.planar(mesh, other);
                        if !separated(triangle, prior) && !separated(prior, triangle) {
                            overlaps = true;
                            break 'cell;
                        }
                    }
                }
                if overlaps {
                    continue;
                }
                for k in cells() {
                    if grid[k].is_empty() {
                        occupied.push(k);
                    }
                    grid[k].push(id);
                }
                used[id] = true;
                chart.faces.push(id);
                for i in 0..2 {
                    chart.low[i] = chart.low[i].min(lo[i]);
                    chart.high[i] = chart.high[i].max(hi[i]);
                }
                for neighbor in adjacent[id] {
                    if neighbor != usize::MAX && !used[neighbor] {
                        queue.push_back(neighbor);
                    }
                }
            }
            if chart.faces.is_empty() {
                return Ok(None);
            }
            charts.push(chart);
            for k in occupied.drain(..) {
                grid[k].clear();
            }
        }
        Ok(Some(charts))
    }
}
