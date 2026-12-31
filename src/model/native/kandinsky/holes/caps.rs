use super::super::incidence::FAN_LIMIT;
use super::plane::Plane;
use super::projected;
use eyre::Result;
use std::collections::HashSet;
use teamy_cancellation::CancellationScope;

type Point = [f64; 3];
type Triangle = [usize; 3];

pub(super) enum Cap {
    Projected(Vec<Triangle>),
    Balanced(Vec<Triangle>),
    Fan([f32; 3]),
}

fn area2([a, b, c]: [Point; 3]) -> f64 {
    (0..3)
        .map(|i| {
            let j = (i + 1) % 3;
            ((b[i] - a[i]) * (c[j] - a[j]) - (b[j] - a[j]) * (c[i] - a[i])).powi(2)
        })
        .sum()
}

// Valid projected and balanced caps cover every outer edge exactly once
// with reverse winding. Each interior edge must have two opposing uses.
fn valid(points: &[Point], faces: &[Triangle], cancel: &CancellationScope) -> Result<bool> {
    let n = points.len();
    if faces.len() + 2 != n {
        return Ok(false);
    }
    let mut edges = HashSet::new();
    for (index, &tri) in faces.iter().enumerate() {
        if index.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        if tri.iter().any(|&i| i >= n) {
            return Ok(false);
        }
        let area = area2(tri.map(|i| points[i]));
        if !area.is_finite() || area <= 0. {
            return Ok(false);
        }
        for i in 0..3 {
            if !edges.insert((tri[i], tri[(i + 1) % 3])) {
                return Ok(false);
            }
        }
    }
    for i in 0..n {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        if !edges.remove(&((i + 1) % n, i)) {
            return Ok(false);
        }
    }
    Ok(edges.iter().all(|&(a, b)| edges.contains(&(b, a))))
}

fn balanced(points: &[Point], cancel: &CancellationScope) -> Result<Option<Vec<Triangle>>> {
    let n = points.len();
    let mut faces = Vec::with_capacity(n - 2);
    let mut tasks = vec![(0, n - 1)];
    while let Some((a, b)) = tasks.pop() {
        if b - a < 2 {
            continue;
        }
        if faces.len().is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let pivot = usize::midpoint(a, b);
        faces.push([a, b, pivot]);
        tasks.push((pivot, b));
        tasks.push((a, pivot));
    }
    let mut best = None;
    let mut score = 0.;
    let trials = n.min(128);
    for step in 0..trials {
        let shift = step * (n - 1) / (trials - 1);
        let mut smallest = f64::INFINITY;
        for (index, &tri) in faces.iter().enumerate() {
            if index.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let area = area2(tri.map(|id| points[(id + shift) % n]));
            if !area.is_finite() || area <= score {
                smallest = 0.;
                break;
            }
            smallest = smallest.min(area);
        }
        if smallest > score {
            best = Some(shift);
            score = smallest;
        }
    }
    let Some(shift) = best else { return Ok(None) };
    for id in faces.as_flattened_mut() {
        *id = (*id + shift) % n;
    }
    if valid(points, &faces, cancel)? {
        Ok(Some(faces))
    } else {
        Ok(None)
    }
}

pub(super) fn select(
    points: &[Point],
    cancel: &CancellationScope,
    mut accept: impl FnMut(&Cap) -> Result<bool>,
) -> Result<Option<Cap>> {
    cancel.bail_if_cancelled()?;
    if !(3..=1_048_576).contains(&points.len()) {
        return Ok(None);
    }
    for chunk in points.chunks(4096) {
        cancel.bail_if_cancelled()?;
        if !chunk
            .as_flattened()
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 1.)
        {
            return Ok(None);
        }
    }
    let Some(plane) = Plane::fit(points, cancel)? else {
        return Ok(None);
    };
    let mut alternate = false;
    if let Some(faces) = projected::triangulate(&plane.xy, cancel)?
        && valid(points, &faces, cancel)?
    {
        let cap = Cap::Projected(faces);
        if accept(&cap)? {
            return Ok(Some(cap));
        }
        alternate = true;
    }
    if (alternate || points.len() > FAN_LIMIT)
        && let Some(faces) = balanced(points, cancel)?
    {
        let cap = Cap::Balanced(faces);
        if accept(&cap)? {
            return Ok(Some(cap));
        }
    }
    if points.len() > FAN_LIMIT {
        return Ok(None);
    }
    // Quantize the actual center before testing areas. A fallback that
    // collapses after the F32 export cannot close a hole.
    for amount in [0., 1.0e-6, 1.0e-4, 1.0e-2] {
        let center = plane.candidate(amount);
        let mut nonzero = true;
        for (i, &first) in points.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let area = area2([points[(i + 1) % points.len()], first, center.map(f64::from)]);
            if !area.is_finite() || area <= 0. {
                nonzero = false;
                break;
            }
        }
        if nonzero {
            let cap = Cap::Fan(center);
            return Ok(accept(&cap)?.then_some(cap));
        }
    }
    Ok(None)
}
