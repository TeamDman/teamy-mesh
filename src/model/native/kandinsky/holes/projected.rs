//! Single-ring ear clipping in projected space. A failed geometric test
//! leaves the entire loop available to a separately validated fallback.
use eyre::Result;
use std::mem::swap;
use teamy_cancellation::CancellationScope;

type Point = [f64; 2];

fn area(a: Point, b: Point, c: Point) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}
fn contains(a: Point, b: Point, c: Point, p: Point) -> bool {
    area(a, b, p) >= 0. && area(b, c, p) >= 0. && area(c, a, p) >= 0.
}

fn ear(id: usize, xy: &[Point], prev: &[usize], next: &[usize]) -> bool {
    let (a, b, c) = (xy[prev[id]], xy[id], xy[next[id]]);
    if area(a, b, c) <= 0. {
        return false;
    }
    let mut other = next[next[id]];
    while other != prev[id] {
        let p = xy[other];
        if contains(a, b, c, p) {
            return false;
        }
        other = next[other];
    }
    true
}

pub(super) fn triangulate(
    xy: &[Point],
    cancel: &CancellationScope,
) -> Result<Option<Vec<[usize; 3]>>> {
    let n = xy.len();
    // A large, folding polygon can require quadratic work. Put large
    // cycles through the bounded-valence construction instead.
    if !(3..=8192).contains(&n) {
        return Ok(None);
    }
    let ccw = (0..n)
        .map(|i| {
            let a = xy[(i + n - 1) % n];
            let b = xy[i];
            (a[0] - b[0]) * (a[1] + b[1])
        })
        .sum::<f64>()
        > 0.;
    let mut prev = (0..n).map(|i| (i + n - 1) % n).collect::<Vec<_>>();
    let mut next = (0..n).map(|i| (i + 1) % n).collect::<Vec<_>>();
    if !ccw {
        swap(&mut prev, &mut next);
    }
    let mut id = if ccw { n - 1 } else { 0 };
    let mut faces = Vec::with_capacity(n - 2);
    let mut remaining = n;
    let mut skipped = 0;
    let mut budget = 130_000_000_usize;
    while remaining > 2 {
        cancel.bail_if_cancelled()?;
        if skipped == remaining || budget < remaining {
            return Ok(None);
        }
        budget -= remaining;
        if !ear(id, xy, &prev, &next) {
            id = next[id];
            skipped += 1;
            continue;
        }
        let (a, b) = (prev[id], next[id]);
        faces.push(if ccw { [a, b, id] } else { [a, id, b] });
        next[a] = b;
        prev[b] = a;
        remaining -= 1;
        skipped = 0;
        id = next[b];
    }
    Ok(Some(faces))
}
