use super::Cells;
use super::Completion;
use super::GRID;
use super::Samples;
use super::gather;
use super::host;
use super::neighbors;
use super::occupied;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

// Group exposed faces by shared grid corners, then extend the search
// region by eight cells on every side, as in the upstream solver.
pub(super) fn region(
    work: &Completion<'_>,
    cancel: &CancellationScope,
) -> Result<(Cells, Samples)> {
    let mut seeds = Cells::new();
    for code in host::<i64>(&work.marching.seeds)? {
        ensure!((0..2048_i64.pow(3)).contains(&code), "Invalid missing cell");
        seeds.insert([
            i32::try_from(code >> 22)?,
            i32::try_from((code >> 11) & 2047)?,
            i32::try_from(code & 2047)?,
        ]);
    }
    let mut broad = Cells::new();
    let mut query = Cells::new();
    let mut size = 0_i64;
    while let Some(seed) = seeds.pop_first() {
        let mut lo = seed;
        let mut hi = seed;
        let mut queue = vec![seed];
        while let Some(p) = queue.pop() {
            cancel.bail_if_cancelled()?;
            for axis in 0..3 {
                lo[axis] = lo[axis].min(p[axis]);
                hi[axis] = hi[axis].max(p[axis]);
            }
            for q in neighbors(p) {
                if seeds.remove(&q) {
                    queue.push(q);
                }
            }
        }
        let lo = lo.map(|v| (v - 8).max(0));
        let hi = hi.map(|v| (v + 8).min(GRID - 1));
        // Include two layers of inactive cells and their outer corners.
        size += (0..3)
            .map(|i| i64::from(hi[i] - lo[i] + 6))
            .product::<i64>();
        ensure!(
            size <= 2_000_000,
            "Sparse boundary region exceeds host budget"
        );
        let range = |a: usize| (lo[a] - 2).max(0)..=(hi[a] + 3).min(GRID);
        for x in range(0) {
            cancel.bail_if_cancelled()?;
            for y in range(1) {
                for z in range(2) {
                    let p = [x, y, z];
                    if (0..3).all(|a| (lo[a]..=hi[a]).contains(&p[a])) {
                        broad.insert(p);
                    }
                    query.insert(p);
                }
            }
        }
    }
    let mut old = Samples::new();
    let keys = query.into_iter().collect::<Vec<_>>();
    gather(
        work.field,
        &keys,
        |p, i, d| {
            old.insert(p, (i, d));
        },
        cancel,
    )?;
    broad.retain(|&p| !occupied(&old, p));
    ensure!(
        broad.len() <= 250_000,
        "Sparse cell contraction exceeds host budget"
    );
    Ok((broad, old))
}
