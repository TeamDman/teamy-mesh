//! Source-side partition of a four-neighbor tetrahedron graph. Nonnegative
//! capacities are widened exactly from float32 before pushing excess. An
//! unreachable node stays on the source side, including ties and isolates.
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::collections::VecDeque;
use teamy_cancellation::CancellationScope;

const BLOCKED: usize = usize::MAX;

pub(super) struct CutNetwork<'a> {
    /// Zero means no edge, vertex IDs are one-based.
    pub(super) links: &'a [[u32; 4]],
    pub(super) capacity: &'a [[f32; 4]],
    pub(super) terminals: &'a [[f32; 2]],
}
struct Residual<'a> {
    links: &'a [[u32; 4]],
    reverse: Vec<[usize; 4]>,
    flow: Vec<[f64; 4]>,
    excess: Vec<f64>,
    drain: Vec<f64>,
    heights: Vec<usize>,
    pending: VecDeque<usize>,
    tolerance: f64,
}
impl CutNetwork<'_> {
    pub(super) fn cost(&self, side: &[bool], cancel: &CancellationScope) -> Result<f64> {
        ensure!(
            side.len() == self.links.len()
                && self.terminals.len() == side.len()
                && self.capacity.len() == side.len(),
            "Wrong partition length"
        );
        let mut sum = 0.;
        for (i, &source) in side.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            sum += f64::from(self.terminals[i][usize::from(source)]);
            if source {
                for (k, &edge) in self.links[i].iter().enumerate() {
                    if edge != 0
                        && !*side
                            .get(edge as usize - 1)
                            .ok_or_else(|| eyre!("Cut link out of bounds"))?
                    {
                        sum += f64::from(self.capacity[i][k]);
                    }
                }
            }
        }
        Ok(sum)
    }
    fn residual(&self, cancel: &CancellationScope) -> Result<Residual<'_>> {
        let n = self.links.len();
        ensure!(
            (1..=1_000_000).contains(&n) && self.capacity.len() == n && self.terminals.len() == n,
            "Invalid cut extent"
        );
        let mut state = Residual {
            links: self.links,
            reverse: Vec::with_capacity(n),
            flow: Vec::with_capacity(n),
            excess: Vec::with_capacity(n),
            drain: Vec::with_capacity(n),
            heights: vec![BLOCKED; n],
            pending: VecDeque::new(),
            tolerance: 0.,
        };
        let mut peak = 0_f64;
        for (id, row) in self.links.iter().enumerate() {
            if id.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let mut inverse = [0; 4];
            for (k, &edge) in row.iter().enumerate() {
                let capacity = self.capacity[id][k];
                ensure!(capacity.is_finite() && capacity >= 0., "Invalid edge cost");
                peak = peak.max(f64::from(capacity));
                if edge == 0 {
                    ensure!(capacity == 0., "Cost without neighbor");
                    continue;
                }
                let next = edge as usize - 1;
                ensure!(
                    next != id && next < n && !row[..k].contains(&edge),
                    "Invalid cut edge"
                );
                inverse[k] = self.links[next]
                    .iter()
                    .position(|e| *e as usize == id + 1)
                    .ok_or_else(|| eyre!("Missing reverse edge"))?;
            }
            state.reverse.push(inverse);
            state.flow.push(self.capacity[id].map(f64::from));
            let [source, sink] = self.terminals[id];
            ensure!(
                [source, sink].into_iter().all(|v| v.is_finite() && v >= 0.),
                "Invalid terminal cost"
            );
            state.excess.push(f64::from(source));
            state.drain.push(f64::from(sink));
        }
        state.tolerance = peak * 1e-12;
        Ok(state)
    }

    pub(super) fn solve(&self, cancel: &CancellationScope) -> Result<Vec<bool>> {
        let mut state = self.residual(cancel)?;
        let batch = self.links.len().max(256) * 4;
        let mut work = 0_usize;
        loop {
            state.relabel(cancel)?;
            if state.pending.is_empty() {
                break;
            }
            for _ in 0..batch {
                let Some(id) = state.pending.pop_front() else {
                    break;
                };
                if work.is_multiple_of(4096) {
                    cancel.bail_if_cancelled()?;
                    ensure!(work < 160_000_000, "Cut exceeded the discharge budget");
                }
                work += 1;
                state.discharge(id);
            }
        }
        Ok(state.heights.into_iter().map(|h| h == BLOCKED).collect())
    }
}
impl Residual<'_> {
    // Reverse BFS in the residual graph also gives the maximal source set
    // once no node with unsent excess can reach the drain.
    fn relabel(&mut self, cancel: &CancellationScope) -> Result<()> {
        self.heights.fill(BLOCKED);
        let mut queue = VecDeque::new();
        for (id, &remaining) in self.drain.iter().enumerate() {
            if id.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            if remaining > self.tolerance {
                self.heights[id] = 1;
                queue.push_back(id);
            }
        }
        self.pending.clear();
        let mut visited = 0_usize;
        while let Some(id) = queue.pop_front() {
            if visited.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            visited += 1;
            if self.excess[id] > self.tolerance {
                self.pending.push_back(id);
            }
            for (slot, &edge) in self.links[id].iter().enumerate() {
                if edge == 0 {
                    continue;
                }
                let other = edge as usize - 1;
                if self.heights[other] == BLOCKED
                    && self.flow[other][self.reverse[id][slot]] > self.tolerance
                {
                    self.heights[other] = self.heights[id] + 1;
                    queue.push_back(other);
                }
            }
        }
        Ok(())
    }
    fn discharge(&mut self, id: usize) {
        let height = self.heights[id];
        let mut excess = self.excess[id];
        if height == 1 {
            let sent = excess.min(self.drain[id]);
            excess -= sent;
            self.drain[id] -= sent;
        }
        let mut best = if self.drain[id] > self.tolerance {
            0
        } else {
            BLOCKED
        };
        for (slot, &edge) in self.links[id].iter().enumerate() {
            if edge == 0 || self.flow[id][slot] <= self.tolerance {
                continue;
            }
            let other = edge as usize - 1;
            if self.heights[other] == height - 1 && excess > self.tolerance {
                let sent = excess.min(self.flow[id][slot]);
                if self.excess[other] <= self.tolerance
                    && self.excess[other] + sent > self.tolerance
                {
                    self.pending.push_back(other);
                }
                self.excess[other] += sent;
                excess -= sent;
                self.flow[id][slot] -= sent;
                self.flow[other][self.reverse[id][slot]] += sent;
            }
            if self.flow[id][slot] > self.tolerance {
                best = best.min(self.heights[other]);
            }
        }
        self.excess[id] = excess;
        if excess > self.tolerance {
            if best >= self.links.len() {
                self.heights[id] = BLOCKED;
            } else {
                self.heights[id] = height.max(best + 1);
                self.pending.push_back(id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::array::from_fn;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn exhaustive_six_node_cuts_include_ties_asymmetry_and_isolates() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let links = [
                [2, 3, 0, 0],
                [1, 3, 4, 0],
                [1, 2, 4, 5],
                [2, 3, 5, 0],
                [3, 4, 0, 0],
                [0; 4],
            ];
            let mut seed = 31415_u32;
            let mut draw = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f32::from(seed.to_be_bytes()[0] % 5)
            };
            for _ in 0..256 {
                let costs = links.map(|row| row.map(|v| if v == 0 { 0. } else { draw() }));
                let terminals = links.map(|_| [draw(), draw()]);
                let graph = CutNetwork {
                    links: &links,
                    capacity: &costs,
                    terminals: &terminals,
                };
                let selected = graph.solve(&scope)?;
                let mut minimum = f64::INFINITY;
                let mut best = 0;
                for mask in 0..64 {
                    let side: [bool; 6] = from_fn(|i| mask & (1 << i) != 0);
                    let cost = graph.cost(&side, &scope)?;
                    if cost < minimum {
                        minimum = cost;
                        best = mask;
                    } else if cost.to_bits() == minimum.to_bits() {
                        best |= mask;
                    }
                }
                let expected: [bool; 6] = from_fn(|i| best & (1 << i) != 0);
                assert_eq!(selected, expected);
            }
            Ok(())
        })
    }
    #[test]
    fn malformed_graphs_and_cancellation_stop_before_discharge() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let terminals = [[1., 0.], [0., 2.]];
            let capacity = [[1., 0., 0., 0.]; 2];
            for links in [
                [[1, 0, 0, 0], [1, 0, 0, 0]],
                [[2, 0, 0, 0], [0; 4]],
                [[2, 2, 0, 0], [1, 0, 0, 0]],
                [[3, 0, 0, 0], [1, 0, 0, 0]],
            ] {
                let _ = CutNetwork {
                    links: &links,
                    capacity: &capacity,
                    terminals: &terminals,
                }
                .solve(&scope)
                .expect_err("invalid graph");
            }
            scope.request_cancel("cancel before heights");
            let _ = CutNetwork {
                links: &[[2, 0, 0, 0], [1, 0, 0, 0]],
                capacity: &capacity,
                terminals: &terminals,
            }
            .solve(&scope)
            .expect_err("cancelled");
            Ok(())
        })
    }
}
