//! Incremental 3D Delaunay insertion. Each cavity is traversed through
//! opposite-face links. Cavity slots are recycled only after the exterior
//! links and all boundary triangles have been recorded.
use super::determinant::orientation;
use super::determinant::sphere;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::cmp::Ordering;
use std::collections::HashMap;
use teamy_cancellation::CancellationScope;

type Point = [f64; 3];
type Cells = Vec<[u32; 4]>;
const NO_CELL: usize = usize::MAX;

#[derive(Clone, Copy)]
struct Cell {
    ids: [u32; 4],
    neighbors: [usize; 4],
    visited: u32,
    removed: bool,
}

impl Cell {
    fn new(ids: [u32; 4]) -> Self {
        Self {
            ids,
            neighbors: [NO_CELL; 4],
            visited: u32::MAX,
            removed: false,
        }
    }

    /// Winding makes [face, inserted vertex] positive on the cavity side.
    fn face(self, opposite: usize) -> [u32; 3] {
        [[1, 3, 2], [0, 2, 3], [0, 3, 1], [0, 1, 2]][opposite].map(|i| self.ids[i])
    }
}

struct CavityFace {
    face: [u32; 3],
    next: usize,
    back: usize,
}

pub(super) struct TetInsert<'a> {
    sites: &'a [Point],
    cells: Vec<Cell>,
    available: Vec<usize>,
    anchor: usize,
    visits: usize,
    check: Vec<usize>,
    removed: Vec<usize>,
    boundary: Vec<CavityFace>,
    edges: HashMap<[u32; 2], (usize, usize)>,
}

impl<'a> TetInsert<'a> {
    pub(super) fn new(sites: &'a [Point], start: u32) -> Result<Self> {
        let mut seed = [start, start + 1, start + 2, start + 3];
        match orientation(seed.map(|i| sites[i as usize])) {
            Ordering::Equal => return Err(eyre!("Degenerate bounding tetrahedron")),
            Ordering::Less => seed.swap(0, 1),
            Ordering::Greater => {}
        }
        Ok(Self {
            sites,
            cells: vec![Cell::new(seed)],
            available: Vec::new(),
            anchor: 0,
            visits: 0,
            check: Vec::new(),
            removed: Vec::new(),
            boundary: Vec::new(),
            edges: HashMap::new(),
        })
    }

    fn tick(&mut self, cancel: &CancellationScope) -> Result<()> {
        self.visits += 1;
        if self.visits.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
            ensure!(self.visits < 80_000_000, "Delaunay traversal limit reached");
        }
        Ok(())
    }

    fn outside(&self, cell: usize, point: Point) -> Option<usize> {
        let vertices = self.cells[cell].ids.map(|i| self.sites[i as usize]);
        (0..4).find(|&i| {
            let mut candidate = vertices;
            candidate[i] = point;
            orientation(candidate) == Ordering::Less
        })
    }

    fn locate(&mut self, point: Point, cancel: &CancellationScope) -> Result<usize> {
        let mut cell = self.anchor;
        for _ in 0..128 {
            self.tick(cancel)?;
            if let Some(side) = self.outside(cell, point) {
                cell = self.cells[cell].neighbors[side];
                ensure!(cell != NO_CELL, "Site outside bounding tetrahedron");
            } else {
                return Ok(cell);
            }
        }
        // A long or cyclic face walk has a finite, independently checked fallback.
        for index in 0..self.cells.len() {
            self.tick(cancel)?;
            if !self.cells[index].removed && self.outside(index, point).is_none() {
                return Ok(index);
            }
        }
        Err(eyre!("Site not located in the tetrahedralization"))
    }

    fn cavity(&mut self, site: u32, cancel: &CancellationScope) -> Result<()> {
        let point = self.sites[site as usize];
        let seed = self.locate(point, cancel)?;
        self.check.clear();
        self.removed.clear();
        self.check.push(seed);
        while let Some(index) = self.check.pop() {
            self.tick(cancel)?;
            let cell = &mut self.cells[index];
            if cell.visited == site {
                continue;
            }
            cell.visited = site;
            ensure!(!cell.removed, "Stale tetrahedral neighbor");
            let vertices = cell.ids.map(|i| self.sites[i as usize]);
            if sphere(vertices, point) != Ordering::Less {
                cell.removed = true;
                self.removed.push(index);
                self.check
                    .extend(cell.neighbors.into_iter().filter(|&id| id != NO_CELL));
            }
        }
        ensure!(!self.removed.is_empty(), "Empty Delaunay cavity");
        self.boundary.clear();
        for (i, &index) in self.removed.iter().enumerate() {
            if i.is_multiple_of(1024) {
                cancel.bail_if_cancelled()?;
            }
            let cell = self.cells[index];
            for (side, next) in cell.neighbors.into_iter().enumerate() {
                if next != NO_CELL && self.cells[next].removed {
                    continue;
                }
                let back = if next == NO_CELL {
                    0
                } else {
                    self.cells[next]
                        .neighbors
                        .iter()
                        .position(|&j| j == index)
                        .ok_or_else(|| eyre!("Missing tetrahedral reverse edge"))?
                };
                self.boundary.push(CavityFace {
                    face: cell.face(side),
                    next,
                    back,
                });
            }
            self.available.push(index);
        }
        ensure!(self.boundary.len() >= 4, "Incomplete Delaunay cavity");
        Ok(())
    }

    pub(super) fn insert(&mut self, site: u32, cancel: &CancellationScope) -> Result<()> {
        self.cavity(site, cancel)?;
        self.edges.clear();
        for (i, facet) in self.boundary.iter().enumerate() {
            if i.is_multiple_of(1024) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = facet.face;
            let mut replacement = Cell::new([a, b, c, site]);
            ensure!(
                orientation(replacement.ids.map(|id| self.sites[id as usize])) == Ordering::Greater,
                "A replacement tetrahedron is inverted or flat"
            );
            replacement.neighbors[3] = facet.next;
            let index = if let Some(free) = self.available.pop() {
                self.cells[free] = replacement;
                free
            } else {
                ensure!(self.cells.len() < 1_000_000, "Delaunay cell limit reached");
                self.cells.push(replacement);
                self.cells.len() - 1
            };
            if facet.next != NO_CELL {
                self.cells[facet.next].neighbors[facet.back] = index;
            }
            for (side, mut key) in [[b, c], [c, a], [a, b]].into_iter().enumerate() {
                key.sort_unstable();
                if let Some((neighbor, back)) = self.edges.remove(&key) {
                    self.cells[neighbor].neighbors[back] = index;
                    self.cells[index].neighbors[side] = neighbor;
                } else {
                    self.edges.insert(key, (index, side));
                }
            }
            self.anchor = index;
        }
        ensure!(self.edges.is_empty(), "Cavity boundary failed to close");
        Ok(())
    }

    pub(super) fn finish(
        self,
        outer: Option<u32>,
        cancel: &CancellationScope,
    ) -> Result<(Cells, Cells)> {
        let mut retained = Vec::new();
        let mut mapped = vec![0; self.cells.len()];
        for (i, cell) in self.cells.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            if cell.removed || outer.is_some_and(|n| cell.ids.iter().any(|&v| v >= n)) {
                continue;
            }
            retained.push(cell.ids);
            mapped[i] = u32::try_from(retained.len())?;
        }
        ensure!(!retained.is_empty(), "No three-dimensional cells");
        let mut neighbors = Vec::with_capacity(retained.len());
        for (i, cell) in self.cells.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            if mapped[i] != 0 {
                neighbors.push(
                    cell.neighbors
                        .map(|j| if j == NO_CELL { 0 } else { mapped[j] }),
                );
            }
        }
        Ok((retained, neighbors))
    }
}
