use crate::asset::contact;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::array::from_fn;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use teamy_cancellation::CancellationScope;

type Triangle = [[f32; 3]; 3];

fn nonzero([first, second, third]: Triangle) -> bool {
    let origin = first.map(f64::from);
    let left: [f64; 3] = from_fn(|i| f64::from(second[i]) - origin[i]);
    let right: [f64; 3] = from_fn(|i| f64::from(third[i]) - origin[i]);
    (0..3).any(|i| {
        let j = (i + 1) % 3;
        left[i] * right[j] - left[j] * right[i] != 0.
    })
}

fn bounds(t: Triangle) -> [[f32; 3]; 2] {
    [
        from_fn(|i| t[0][i].min(t[1][i]).min(t[2][i])),
        from_fn(|i| t[0][i].max(t[1][i]).max(t[2][i])),
    ]
}

pub(super) fn check(
    points: &[[f32; 3]],
    faces: &[[usize; 3]],
    added: usize,
    cancel: &CancellationScope,
) -> Result<()> {
    ensure!(
        added > 0 && added <= faces.len() && faces.len() <= 200_000,
        "Invalid patch size"
    );
    let mut touched = vec![false; points.len()];
    for &v in faces[..added].as_flattened() {
        touched[v] = true;
    }
    let mut coords = BTreeMap::new();
    for (i, &p) in points.iter().enumerate() {
        ensure!(p.iter().all(|x| x.is_finite()), "Nonfinite added vertex");
        let key = p.map(|v| if v == 0. { 0 } else { v.to_bits() });
        if let Some(j) = coords.insert(key, i) {
            ensure!(!touched[i] && !touched[j], "Coincident added vertices");
        }
    }
    let mut unique = BTreeSet::new();
    let mut star = vec![BTreeMap::new(); points.len()];
    let mut boxes = Vec::with_capacity(faces.len());
    for (i, &face) in faces.iter().enumerate() {
        if i.is_multiple_of(1024) {
            cancel.bail_if_cancelled()?;
        }
        let mut sorted = face;
        sorted.sort_unstable();
        ensure!(unique.insert(sorted), "Duplicate triangle near patch");
        let triangle = face.map(|v| points[v]);
        ensure!(i >= added || nonzero(triangle), "Degenerate added triangle");
        boxes.push(bounds(triangle));
        for (j, v) in face.into_iter().enumerate() {
            if touched[v] {
                ensure!(
                    star[v]
                        .insert(face[(j + 1) % 3], face[(j + 2) % 3])
                        .is_none(),
                    "Duplicate oriented edge"
                );
            }
        }
    }
    // With consistently directed triangles, a vertex link must be
    // exactly one closed cycle. Every incident edge then has two uses.
    for (v, links) in star.into_iter().enumerate() {
        if !touched[v] {
            continue;
        }
        let start = *links
            .keys()
            .next()
            .ok_or_else(|| eyre!("Empty vertex fan"))?;
        let mut next = start;
        for n in 1..=links.len() {
            next = *links
                .get(&next)
                .ok_or_else(|| eyre!("Open surface boundary"))?;
            ensure!(
                (next == start) == (n == links.len()),
                "Disconnected vertex fan"
            );
        }
    }
    let mut order = (0..faces.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|&a, &b| boxes[a][0][0].total_cmp(&boxes[b][0][0]));
    for i in 0..added {
        cancel.bail_if_cancelled()?;
        let [lo, hi] = boxes[i];
        // Each marching triangle is wholly inside a single 2048-grid cell.
        let start = order.partition_point(|&j| boxes[j][0][0] < lo[0] - 1. / 1024.);
        for &j in &order[start..] {
            if boxes[j][0][0] > hi[0] {
                break;
            }
            if j <= i || (0..3).any(|d| boxes[j][1][d] < lo[d] || boxes[j][0][d] > hi[d]) {
                continue;
            }
            ensure!(
                !contact(faces[i].map(|k| points[k]), faces[j].map(|k| points[k])),
                "Intersection involving a patch face"
            );
        }
    }
    Ok(())
}
