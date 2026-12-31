use super::Cells;
use super::Field;
use super::GRID;
use super::ISO;
use super::Point;
use super::Samples;
use super::Signs;
use super::adjacent;
use super::corners;
use super::cut::Cut;
use super::gather;
use super::neighbors;
use super::occupied;
use super::sign;
use crate::asset::DisjointSet;
use eyre::Result;
use eyre::ensure;
use std::collections::BTreeMap;
use teamy_cancellation::CancellationScope;

pub(super) struct Classes {
    owner: BTreeMap<Point, usize>,
    representatives: Vec<Point>,
    fixed: Vec<i8>,
}

fn pin(target: &mut i8, label: i8) -> Result<()> {
    ensure!(
        *target == 0 || *target == label,
        "Conflicting frozen corner signs"
    );
    *target = label;
    Ok(())
}

impl Classes {
    pub(super) fn build(cells: &Cells, old: &Samples, cancel: &CancellationScope) -> Result<Self> {
        let mut keys = Cells::new();
        let mut halo = Cells::new();
        for (i, &p) in cells.iter().enumerate() {
            if i.is_multiple_of(512) {
                cancel.bail_if_cancelled()?;
            }
            keys.extend(corners(p));
            halo.extend(neighbors(p));
        }
        let first = halo
            .iter()
            .filter(|p| !cells.contains(*p) && !occupied(old, **p))
            .copied()
            .collect::<Vec<_>>();
        for chunk in first.chunks(1024) {
            cancel.bail_if_cancelled()?;
            for &p in chunk {
                halo.extend(neighbors(p));
            }
            ensure!(halo.len() <= 2_000_000, "Excessive boundary class extent");
        }
        let mut nodes = BTreeMap::new();
        let mut sets = DisjointSet::default();
        for (i, p) in halo.into_iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.bail_if_cancelled()?;
            }
            if cells.contains(&p) || occupied(old, p) {
                continue;
            }
            let ids = corners(p).map(|q| *nodes.entry(q).or_insert_with(|| sets.push()));
            for &id in &ids[1..] {
                sets.join(ids[0], id);
            }
        }
        let mut known = BTreeMap::new();
        for (p, &(_, d)) in old {
            if let Some(&i) = nodes.get(p) {
                pin(known.entry(sets.root(i)).or_default(), sign(d))?;
            }
        }
        let mut roots = BTreeMap::new();
        let mut owner = BTreeMap::new();
        let mut fixed = Vec::new();
        let mut representatives = Vec::new();
        for (i, p) in keys.into_iter().enumerate() {
            if i.is_multiple_of(1024) {
                cancel.bail_if_cancelled()?;
            }
            let root = if let Some(&node) = nodes.get(&p) {
                sets.root(node)
            } else {
                sets.push()
            };
            let id = *roots.entry(root).or_insert_with(|| {
                representatives.push(p);
                fixed.push(*known.get(&root).unwrap_or(&0));
                fixed.len() - 1
            });
            if let Some(&(_, d)) = old.get(&p) {
                pin(&mut fixed[id], sign(d))?;
            }
            owner.insert(p, id);
        }
        Ok(Self {
            owner,
            representatives,
            fixed,
        })
    }

    fn signs(self) -> Result<Signs> {
        ensure!(
            self.fixed.iter().all(|s| s.abs() == 1),
            "Unresolved surface sign"
        );
        Ok(self
            .owner
            .into_iter()
            .map(|(p, i)| (p, self.fixed[i]))
            .collect())
    }

    pub(super) fn provisional(
        mut self,
        field: &Field,
        cancel: &CancellationScope,
    ) -> Result<Signs> {
        // The first known sample in signed XYZ order wins ties at a given
        // distance. Probe the original lattice, including outside our halo.
        for radius in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128] {
            cancel.bail_if_cancelled()?;
            let mut targets = Vec::new();
            let mut query = Vec::new();
            for (i, &p) in self.representatives.iter().enumerate() {
                if self.fixed[i] == 0 {
                    for q in adjacent(p, radius) {
                        if q.iter().all(|v| (0..=GRID).contains(v)) {
                            targets.push(i);
                            query.push(q);
                        }
                    }
                }
            }
            if targets.is_empty() {
                break;
            }
            let mut hits = BTreeMap::new();
            gather(
                field,
                &query,
                |p, _, d| {
                    hits.insert(p, sign(d));
                },
                cancel,
            )?;
            for (q, i) in query.into_iter().zip(targets) {
                if self.fixed[i] == 0
                    && let Some(label) = hits.get(&q)
                {
                    self.fixed[i] = *label;
                }
            }
        }
        for val in &mut self.fixed {
            if *val == 0 {
                *val = 1;
            }
        }
        self.signs()
    }

    pub(super) fn solve(
        mut self,
        cells: &Cells,
        old: &Samples,
        cancel: &CancellationScope,
    ) -> Result<Signs> {
        for (i, (&p, &id)) in self.owner.iter().enumerate() {
            if i.is_multiple_of(512) {
                cancel.bail_if_cancelled()?;
            }
            if old.contains_key(&p) {
                continue;
            }
            for label in [-1_i8, 1] {
                let (mut lo, mut hi) = (1e-6_f64, 2.0_f64);
                for q in adjacent(p, 1) {
                    if let Some(&(_, d)) = old.get(&q)
                        && sign(d) != label
                    {
                        let delta = (f64::from(d) - f64::from(ISO)).abs();
                        lo = lo.max(delta / 99.);
                        hi = hi.min(delta * 99.);
                    }
                }
                if lo > hi + 1e-12 {
                    pin(&mut self.fixed[id], -label)?;
                }
            }
        }
        let mut cut = Cut::new(&self.fixed);
        for &p in cells {
            let labels = corners(p).map(|q| self.owner[&q]);
            cut.charge(labels);
        }
        cut.solve(&mut self.fixed, cancel)?;
        self.signs()
    }
}
