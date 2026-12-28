use super::field::Field;
use super::surface::Surface;
use crate::asset::add;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::scale;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use std::collections::HashMap;
use teamy_cancellation::CancellationScope;

/// Use the same cube diagonal at every location. Splitting each cell into
/// six tetrahedra eliminates ambiguous face crossings and keeps shared edges welded.
struct Extraction<'a> {
    field: &'a Field,
    mesh: Surface,
    edges: HashMap<(usize, usize), u32>,
}
impl Field {
    pub(super) fn extract(&self, cancel: &CancellationScope) -> Result<Surface> {
        let mut state = Extraction {
            field: self,
            mesh: Surface::default(),
            edges: HashMap::new(),
        };
        let n = self.side;
        let offsets = [0, n * n, n, n * n + n, 1, n * n + 1, n + 1, n * n + n + 1];
        for x in 0..n - 1 {
            for y in 0..n - 1 {
                if y.is_multiple_of(16) {
                    cancel.bail_if_cancelled()?;
                }
                for z in 0..n - 1 {
                    let base = (x * n + y) * n + z;
                    let inside = self.values[base] >= 128;
                    if offsets[1..]
                        .iter()
                        .all(|&k| (self.values[base + k] >= 128) == inside)
                    {
                        continue;
                    }
                    let cube = offsets.map(|k| base + k);
                    for &[first, last] in &[[1, 3], [3, 2], [2, 6], [6, 4], [4, 5], [5, 1]] {
                        state.tetrahedron([cube[0], cube[first], cube[last], cube[7]])?;
                    }
                }
            }
            // Only the next x plane has reusable edge crossings.
            state.edges.retain(|&(a, _), _| a >= (x + 1) * n * n);
        }
        ensure!(
            !state.mesh.faces.is_empty(),
            "No surface found. Try a finer remesh grid"
        );
        Ok(state.mesh)
    }
}
impl Extraction<'_> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "Grid coordinates are integral and bounded by 516"
    )]
    fn position(&self, index: usize) -> [f32; 3] {
        let n = self.field.side;
        [index / (n * n), index / n % n, index % n].map(|v| v as f32)
    }

    fn vertex(&mut self, first: usize, last: usize) -> Result<u32> {
        let (a, b) = (first.min(last), first.max(last));
        if let Some(&index) = self.edges.get(&(a, b)) {
            return Ok(index);
        }
        let left = f32::from(self.field.values[a]);
        let right = f32::from(self.field.values[b]);
        let t = ((127.5 - left) / (right - left)).clamp(0.02, 0.98);
        let start = self.position(a);
        let delta = sub(self.position(b), start);
        let point = add(
            self.field.origin,
            scale(add(start, scale(delta, t)), self.field.step),
        );
        ensure!(
            self.mesh.points.len() < 4_000_000,
            "Surface exceeds 4M vertices. Choose a coarser remesh grid"
        );
        let id = u32::try_from(self.mesh.points.len())?;
        self.mesh.points.push(point);
        self.edges.insert((a, b), id);
        Ok(id)
    }

    fn triangle(&mut self, mut ids: [u32; 3], toward_air: [f32; 3]) {
        let [a, b, c] = ids.map(|i| self.mesh.points[i as usize]);
        if dot(cross(sub(b, a), sub(c, a)), toward_air) < 0. {
            ids.swap(1, 2);
        }
        self.mesh.faces.push(ids);
    }

    fn tetrahedron(&mut self, indices: [usize; 4]) -> Result<()> {
        let mut inside = [0; 4];
        let mut outside = [0; 4];
        let mut n = 0;
        let mut m = 0;
        for i in indices {
            if self.field.values[i] >= 128 {
                inside[n] = i;
                n += 1;
            } else {
                outside[m] = i;
                m += 1;
            }
        }
        if n == 0 || m == 0 {
            return Ok(());
        }
        let air = sub(self.position(outside[0]), self.position(inside[0]));
        if n == 2 {
            let first = self.vertex(inside[0], outside[0])?;
            let second = self.vertex(inside[0], outside[1])?;
            let third = self.vertex(inside[1], outside[1])?;
            let fourth = self.vertex(inside[1], outside[0])?;
            self.triangle([first, second, third], air);
            self.triangle([first, third, fourth], air);
        } else {
            let (corner, others) = if n == 1 {
                (inside[0], outside)
            } else {
                (outside[0], inside)
            };
            let ids = [
                self.vertex(corner, others[0])?,
                self.vertex(corner, others[1])?,
                self.vertex(corner, others[2])?,
            ];
            self.triangle(ids, air);
        }
        Ok(())
    }
}
