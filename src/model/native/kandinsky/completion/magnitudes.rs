use super::Cells;
use super::ISO;
use super::Point;
use super::Samples;
use super::Signs;
use super::corners;
use super::sign;
use eyre::Result;
use eyre::ensure;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use teamy_cancellation::CancellationScope;

fn distance(value: f32) -> f64 {
    (f64::from(value) - f64::from(ISO)).abs()
}

fn restrict(bounds: &mut (f64, f64), source: (f64, f64)) {
    let span = 99.0_f64.ln();
    bounds.0 = bounds.0.max(source.0 - span);
    bounds.1 = bounds.1.min(source.1 + span);
}

fn propagate(
    edges: &[(usize, usize)],
    bounds: &mut [(f64, f64)],
    cancel: &CancellationScope,
) -> Result<()> {
    for _ in 0..1024 {
        cancel.bail_if_cancelled()?;
        let prev = bounds.to_vec();
        for &(a, b) in edges {
            restrict(&mut bounds[a], prev[b]);
            restrict(&mut bounds[b], prev[a]);
        }
        if bounds == prev {
            return Ok(());
        }
    }
    eyre::bail!("Coupled crossing bounds did not converge");
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "The surface stores FP32 values. Strict signs and margins are verified after rounding."
)]
pub(super) fn assign(
    cells: &Cells,
    old: &Samples,
    labels: &Signs,
    start: i32,
    cancel: &CancellationScope,
) -> Result<Samples> {
    let mut edges = BTreeSet::new();
    let mut points = Cells::new();
    for &p in cells {
        cancel.bail_if_cancelled()?;
        let cube = corners(p);
        for (i, &a) in cube.iter().enumerate() {
            if let Some(&(_, d)) = old.get(&a) {
                ensure!(labels[&a] == sign(d), "Original sample sign changed");
            } else {
                points.insert(a);
            }
            for bit in [1, 2, 4] {
                let b = cube[i | bit];
                if labels[&a] != labels[&b] {
                    edges.insert((a, b));
                }
            }
        }
    }
    let ids = points
        .into_iter()
        .enumerate()
        .map(|(i, p)| (p, i))
        .collect::<BTreeMap<Point, usize>>();
    let mut bounds = vec![(1e-6_f64.ln(), 2.0_f64.ln()); ids.len()];
    let mut coupled = Vec::new();
    for &(a, b) in &edges {
        match (ids.get(&a), ids.get(&b)) {
            (Some(&i), Some(&j)) => coupled.push((i, j)),
            (Some(&i), None) => {
                let d = distance(old[&b].1).ln();
                restrict(&mut bounds[i], (d, d));
            }
            (None, Some(&j)) => {
                let d = distance(old[&a].1).ln();
                restrict(&mut bounds[j], (d, d));
            }
            (None, None) => {}
        }
    }
    propagate(&coupled, &mut bounds, cancel)?;
    let mut fresh = Samples::new();
    for (p, i) in ids {
        let (lo, hi) = bounds[i];
        ensure!(lo <= hi + 1e-12, "Incompatible crossing bounds");
        let magnitude = lo.max(hi.min(0.05_f64.ln())).exp();
        let value = (f64::from(ISO) + f64::from(labels[&p]) * magnitude) as f32;
        ensure!(
            value.is_finite() && value != ISO && sign(value) == labels[&p],
            "Corner sign lost in FP32"
        );
        fresh.insert(p, (start + i32::try_from(i)?, value));
    }
    let sample = |p: &Point| distance(fresh.get(p).unwrap_or_else(|| &old[p]).1);
    for (a, b) in edges {
        if fresh.contains_key(&a) || fresh.contains_key(&b) {
            let ratio = sample(&a) / (sample(&a) + sample(&b));
            ensure!(
                (0.00999..=0.99001).contains(&ratio),
                "Crossing too close to a corner"
            );
        }
    }
    Ok(fresh)
}
