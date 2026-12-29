//! Test orientation and every possible positive-area overlap before baking.
//! The sorted sweep has a fixed budget for long, thin or folded charts.
use super::chart::separated;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

struct Bound {
    index: usize,
    min: [f32; 2],
    max: [f32; 2],
}

pub(super) fn simple(
    triangles: &[[[f32; 2]; 3]],
    budget: &mut usize,
    cancel: &CancellationScope,
) -> Result<bool> {
    let mut bounds = Vec::with_capacity(triangles.len());
    for (index, triangle) in triangles.iter().enumerate() {
        if index.is_multiple_of(2048) {
            cancel.bail_if_cancelled()?;
        }
        if !triangle.iter().flatten().all(|v| v.is_finite()) {
            return Ok(false);
        }
        let [a, b, c] = triangle.map(|point| point.map(f64::from));
        if (b[0] - a[0]) * (c[1] - a[1]) <= (b[1] - a[1]) * (c[0] - a[0]) {
            return Ok(false);
        }
        let min = from_fn(|k| triangle[0][k].min(triangle[1][k]).min(triangle[2][k]));
        let max = from_fn(|k| triangle[0][k].max(triangle[1][k]).max(triangle[2][k]));
        bounds.push(Bound { index, min, max });
    }
    bounds.sort_unstable_by(|a, b| a.min[0].total_cmp(&b.min[0]).then(a.index.cmp(&b.index)));
    for (i, current) in bounds.iter().enumerate() {
        if i.is_multiple_of(1024) {
            cancel.bail_if_cancelled()?;
        }
        for other in &bounds[i + 1..] {
            if current.max[0] <= other.min[0] {
                break;
            }
            ensure!(
                *budget > 0,
                "PEC overlap limit reached. Reduce the triangle count or use the standard atlas"
            );
            *budget -= 1;
            if current.max[1] <= other.min[1] || other.max[1] <= current.min[1] {
                continue;
            }
            let first = triangles[current.index];
            let second = triangles[other.index];
            if !separated(first, second) && !separated(second, first) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn adjacent_faces_pass_and_duplicate_or_inverted_faces_fail() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let mut budget = 32;
            let a = [[0., 0.], [1., 0.], [0., 1.]];
            let b = [[0., 1.], [1., 0.], [1., 1.]];
            assert!(simple(&[a, b], &mut budget, &cancel)?);
            assert!(!simple(&[a, a], &mut budget, &cancel)?);
            assert!(!simple(&[[a[1], a[0], a[2]]], &mut budget, &cancel)?);
            let _ = simple(&[a, b], &mut 0, &cancel).expect_err("work bound");
            Ok(())
        })
    }
}
