use eyre::Result;
use eyre::ensure;
use std::collections::VecDeque;
use teamy_cancellation::CancellationScope;

// Source-reachable classes are positive. A mixed hyperedge pays a unit
// cut through its two auxiliary nodes, regardless of its number of corners.
// Resolve ties by the smallest reachable source set in the residual graph.
pub(super) struct Cut {
    nodes: Vec<Vec<usize>>,
    endpoints: Vec<usize>,
    capacity: Vec<u32>,
    class: Vec<usize>,
}
const SOURCE: usize = 0;
const SINK: usize = 1;
const FIXED: u32 = 1_000_000;

impl Cut {
    pub(super) fn new(fixed: &[i8]) -> Self {
        let mut size = 2;
        let class = fixed
            .iter()
            .map(|&label| match label {
                1 => SOURCE,
                -1 => SINK,
                _ => {
                    size += 1;
                    size - 1
                }
            })
            .collect();
        Self {
            nodes: vec![Vec::new(); size],
            endpoints: vec![],
            capacity: vec![],
            class,
        }
    }
    fn edge(&mut self, a: usize, b: usize, cost: u32) {
        self.nodes[a].push(self.capacity.len());
        self.nodes[b].push(self.capacity.len() + 1);
        self.endpoints.extend_from_slice(&[b, a]);
        self.capacity.extend_from_slice(&[cost, 0]);
    }
    pub(super) fn charge(&mut self, corners: [usize; 8]) {
        let mut ids = corners.map(|c| self.class[c]);
        ids.sort_unstable();
        if ids[0] == ids[7] || (ids.contains(&SOURCE) && ids.contains(&SINK)) {
            return;
        }
        let a = self.nodes.len();
        let b = a + 1;
        self.nodes.extend([Vec::new(), Vec::new()]);
        self.edge(a, b, 1);
        for (i, &v) in ids.iter().enumerate() {
            if i == 0 || ids[i - 1] != v {
                self.edge(v, a, FIXED);
                self.edge(b, v, FIXED);
            }
        }
    }
    fn path(&self, entry: &mut [usize], cancel: &CancellationScope) -> Result<bool> {
        entry.fill(usize::MAX);
        let mut queue = VecDeque::from([SOURCE]);
        entry[SOURCE] = 0;
        while let Some(v) = queue.pop_front() {
            if v.is_multiple_of(512) {
                cancel.bail_if_cancelled()?;
            }
            for &edge in &self.nodes[v] {
                let w = self.endpoints[edge];
                if self.capacity[edge] > 0 && entry[w] == usize::MAX {
                    entry[w] = edge;
                    if w == SINK {
                        return Ok(true);
                    }
                    queue.push_back(w);
                }
            }
        }
        Ok(false)
    }
    pub(super) fn solve(mut self, labels: &mut [i8], cancel: &CancellationScope) -> Result<()> {
        ensure!(
            self.nodes.len() <= 100_000,
            "Surface cut exceeds host budget"
        );
        let mut entry = vec![0; self.nodes.len()];
        while self.path(&mut entry, cancel)? {
            let mut v = SINK;
            while v != SOURCE {
                let e = entry[v];
                self.capacity[e] -= 1;
                self.capacity[e ^ 1] += 1;
                v = self.endpoints[e ^ 1];
            }
        }
        for (label, id) in labels.iter_mut().zip(self.class) {
            *label = if entry[id] == usize::MAX { -1 } else { 1 };
        }
        Ok(())
    }
}
