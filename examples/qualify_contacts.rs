//! Independent check on small synthetic GLBs. Sweep X bounds, then look
//! for an edge piercing the strict interior of the other face. Exact signs
//! on the stored dyadic coordinates give a lower bound on crossing pairs.
//! Coincident and edge-only intervals can evade this proof.
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::array::from_fn;
use std::env;
use std::io::Write;
use std::io::stdout;
use std::path::Path;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;
use teamy_mesh::asset::Asset;

type Shape = [[f32; 3]; 3];
type Point = [i128; 3];
type Triangle = [Point; 3];

#[derive(Clone, Copy)]
struct Face {
    id: usize,
    points: Shape,
    low: [f32; 3],
    high: [f32; 3],
}

impl Face {
    fn new(id: usize, points: Shape) -> Self {
        let [first, second, third] = points;
        Self {
            id,
            points,
            low: from_fn(|i| first[i].min(second[i]).min(third[i])),
            high: from_fn(|i| first[i].max(second[i]).max(third[i])),
        }
    }
}

// A float32 is exactly this signed integer times 2^(shift-149).
fn parts(value: f32) -> (i128, u32) {
    let raw = value.to_bits();
    let exponent = (raw >> 23) & 255;
    let bits = (raw & 0x7f_ffff) | (u32::from(exponent != 0) << 23);
    let magnitude = i128::from(bits);
    let mantissa = if value.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    };
    (mantissa, exponent.saturating_sub(1))
}

fn coordinates(left: Shape, right: Shape) -> Result<[Triangle; 2]> {
    let mut points = [[[0_i128; 3]; 3]; 2];
    let mut bits = 0;
    for dim in 0..3 {
        let unit = left
            .iter()
            .chain(&right)
            .map(|p| parts(p[dim]))
            .filter(|p| p.0 != 0)
            .map(|p| p.1)
            .min()
            .unwrap_or_default();
        let mut low = i128::MAX;
        let mut high = i128::MIN;
        for (src, dst) in [left, right].into_iter().zip(&mut points) {
            for (input, out) in src.into_iter().zip(dst) {
                let (mantissa, shift) = parts(input[dim]);
                let raw = if mantissa == 0 {
                    0
                } else {
                    let delta = shift - unit;
                    ensure!(delta <= 100, "Fixture needs a wider coordinate type");
                    mantissa << delta
                };
                low = low.min(raw);
                high = high.max(raw);
                out[dim] = raw;
            }
        }
        bits += 128 - (high - low).leading_zeros();
    }
    // A determinant has at most six products; each uses each dimension
    // exactly once. Leave three magnitude bits and the sign bit.
    ensure!(bits <= 124, "Fixture needs wider products ({bits} bits)");
    Ok(points)
}

fn orient(origin: Point, first: Point, second: Point, last: Point) -> i128 {
    let delta = |v: Point| -> Point { from_fn(|i| v[i] - origin[i]) };
    let edge = delta(first);
    let p = delta(second);
    let q = delta(last);
    edge[0] * (p[1] * q[2] - p[2] * q[1])
        + edge[1] * (p[2] * q[0] - p[0] * q[2])
        + edge[2] * (p[0] * q[1] - p[1] * q[0])
}
fn pierces(from: Point, to: Point, [first, second, third]: Triangle) -> bool {
    let before = orient(first, second, third, from).signum();
    if before == 0 || before != -orient(first, second, third, to).signum() {
        return false;
    }
    let first_side = orient(from, to, first, second).signum();
    first_side != 0
        && first_side == orient(from, to, second, third).signum()
        && first_side == orient(from, to, third, first).signum()
}

fn witness(a: Shape, b: Shape) -> Result<bool> {
    let [left, right] = coordinates(a, b)?;
    Ok((0..3).any(|i| {
        let j = (i + 1) % 3;
        pierces(left[i], left[j], right) || pierces(right[i], right[j], left)
    }))
}

fn check(path: &Path, cancel: &CancellationScope) -> Result<()> {
    let asset = Asset::open(path, cancel)?;
    ensure!(
        asset.triangles().len() <= 32_000,
        "Use a caddy-sized export"
    );
    let extra = asset
        .inspect_overlaps(|_| {}, cancel)?
        .overlaps
        .ok_or_else(|| eyre!("Missing extended audit"))?;
    let audit = &extra.geometry;
    ensure!(audit.complete, "Complete audit needed");
    let mut faces: Vec<_> = asset
        .triangles()
        .enumerate()
        .map(|(id, t)| Face::new(id, t))
        .collect();
    faces.sort_unstable_by(|l, r| l.low[0].total_cmp(&r.low[0]).then(l.id.cmp(&r.id)));
    let mut hits = Vec::new();
    let mut affected = vec![false; faces.len()];
    let mut candidates = 0_u64;
    let mut visited = 0_u64;
    for (slot, face) in faces.iter().enumerate() {
        for other in &faces[slot + 1..] {
            if other.low[0] > face.high[0] {
                break;
            }
            if visited.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
                ensure!(visited < 50_000_000, "Sweep work limit reached");
            }
            visited += 1;
            if (1..3).any(|d| face.low[d] > other.high[d] || other.low[d] > face.high[d]) {
                continue;
            }
            candidates += 1;
            ensure!(candidates <= 1_500_000, "Too many candidates");
            if witness(face.points, other.points)? {
                affected[face.id] = true;
                affected[other.id] = true;
                hits.push([face.id.min(other.id), face.id.max(other.id)]);
            }
        }
    }
    hits.sort_unstable();
    let touched = affected.iter().filter(|&&v| v).count();
    writeln!(
        stdout(),
        "{} · {} candidates · {} exact witnesses · {} faces · {} crossing pairs",
        path.display(),
        candidates,
        hits.len(),
        touched,
        audit.overlapping_pairs - audit.coplanar_pairs
    )?;
    ensure!(
        candidates == audit.tested_pairs,
        "Bounding-box disagreement"
    );
    ensure!(
        u64::try_from(hits.len())? == audit.overlapping_pairs - audit.coplanar_pairs,
        "An open-segment count and its strict edge witnesses differ. Inspect degenerate configurations."
    );
    if audit.coplanar_pairs == 0 {
        ensure!(
            touched == audit.affected_triangles && hits.starts_with(&audit.examples),
            "Affected faces or examples disagree"
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let paths: Vec<_> = env::args_os().skip(1).collect();
    ensure!(!paths.is_empty(), "Supply one or more synthetic caddy GLBs");
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        for path in paths {
            check(Path::new(&path), &scope)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_proper_piercing_needs_all_three_strict_signs() -> Result<()> {
        let base = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let knife = [[0.2, 0.2, -1.], [0.2, 0.2, 1.], [1., 1., 1.]];
        let touch = [[1., 0., -1.], [1., 0., 1.], [2., 0., 0.]];
        assert!(witness(base, knife)?);
        assert!(witness(knife, base)?);
        assert!(!witness(base, touch)?);
        assert!(!witness(base, base)?);
        let scale = |tri: Shape| tri.map(|p| [p[0] * 1.0e-28, p[1] * 1.0e28, p[2]]);
        assert!(witness(scale(base), scale(knife))?);
        Ok(())
    }
}
