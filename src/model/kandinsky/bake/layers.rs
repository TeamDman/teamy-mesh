use super::VIEW;
use super::edges::grow;
use eyre::Result;
use teamy_cancellation::CancellationScope;

#[derive(Clone, Copy)]
struct Layers {
    near: f32,
    far: f32,
    scale: f32,
}

fn median(xs: &mut [f32]) -> f32 {
    xs.sort_unstable_by(f32::total_cmp);
    f32::midpoint(xs[(xs.len() - 1) / 2], xs[xs.len() / 2])
}

#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "Four-pixel interior and row/column offsets of at most four"
)]
fn band(depth: &[f32], i: usize, dir: [f32; 2], side: f64, noise: f32) -> Option<(f32, f32)> {
    let [dx, dy] = dir.map(f64::from);
    let mut band = [0.; 6];
    let mut n = 0;
    for offset in [2., 3.] {
        for t in [-1., 0., 1.] {
            let row = (f64::from((i / VIEW) as u16) + side * offset * dy + t * dx).round_ties_even()
                as usize;
            let col = (f64::from((i % VIEW) as u16) + side * offset * dx - t * dy).round_ties_even()
                as usize;
            if row < VIEW && col < VIEW && depth[row * VIEW + col] != 0. {
                band[n] = depth[row * VIEW + col];
                n += 1;
            }
        }
    }
    if n < 4 {
        return None;
    }
    let values = &mut band[..n];
    let center = median(values);
    for v in &mut *values {
        *v = (*v - center).abs();
    }
    Some((center, (median(values) * 1.4826).max(noise)))
}

fn layers(depth: &[f32], i: usize, noise: f32) -> Option<Layers> {
    let stride = VIEW;
    let gx = depth[i - stride + 1] - depth[i - stride - 1]
        + 2. * (depth[i + 1] - depth[i - 1])
        + depth[i + stride + 1]
        - depth[i + stride - 1];
    let gy = (depth[i + stride - 1] + 2. * depth[i + stride] + depth[i + stride + 1])
        - (depth[i - stride - 1] + 2. * depth[i - stride] + depth[i - stride + 1]);
    let mag = gx.hypot(gy);
    if mag <= noise {
        return None;
    }
    let dir = [gx / mag, gy / mag];
    let (a, scale_a) = band(depth, i, dir, -1., noise)?;
    let (b, scale_b) = band(depth, i, dir, 1., noise)?;
    let delta = (a - b).abs();
    if delta < 4. * scale_a.hypot(scale_b)
        || (depth[i] - a).abs().min((depth[i] - b).abs()) > 0.25 * delta
    {
        return None;
    }
    Some(Layers {
        near: a.max(b),
        far: a.min(b),
        scale: if a > b { scale_a } else { scale_b },
    })
}

// Two chamfer sweeps, with the 5x5 Euclidean mask (1, 1.4, 2.1969).
fn nearest(verified: &[Option<Layers>], cancel: &CancellationScope) -> Result<Vec<usize>> {
    let mut labels = vec![usize::MAX; verified.len()];
    let mut cost = vec![u32::MAX / 2; verified.len()];
    let w = VIEW;
    let terms = [
        (2 * w + 1, 143_976),
        (2 * w - 1, 143_976),
        (w + 2, 143_976),
        (w + 1, 91_750),
        (w, 65_536),
        (w - 1, 91_750),
        (w - 2, 143_976),
        (1, 65_536),
    ];
    for forward in [true, false] {
        for k in 0..labels.len() {
            if k.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let i = if forward { k } else { labels.len() - 1 - k };
            if verified[i].is_some() {
                cost[i] = 0;
                labels[i] = i;
                continue;
            }
            for (delta, dist) in terms {
                let j = if forward {
                    i.wrapping_sub(delta)
                } else {
                    i + delta
                };
                if j >= labels.len() || (i % w).abs_diff(j % w) > 2 {
                    continue;
                }
                if cost[j] + dist < cost[i] {
                    cost[i] = cost[j] + dist;
                    labels[i] = labels[j];
                }
            }
        }
    }
    Ok(labels)
}

pub(super) fn near_edges(
    d: &[f32],
    background: &[bool],
    edges: &[bool],
    cancel: &CancellationScope,
) -> Result<Vec<bool>> {
    let min = d
        .iter()
        .copied()
        .filter(|&v| v != 0.)
        .fold(f32::INFINITY, f32::min);
    let max = d.iter().copied().fold(0., f32::max);
    let noise = ((max - min) * 1e-6).max(f32::EPSILON);
    let mut verified = vec![None; d.len()];
    for (i, &edge) in edges.iter().enumerate() {
        if edge
            && !background[i]
            && (1..VIEW - 1).contains(&(i % VIEW))
            && (1..VIEW - 1).contains(&(i / VIEW))
        {
            verified[i] = layers(d, i, noise);
        }
    }
    if verified.iter().all(Option::is_none) {
        return Ok(vec![false; d.len()]);
    }
    let narrow = grow(edges, 1);
    let wide = grow(edges, 4);
    let nearest = nearest(&verified, cancel)?;
    let mut result = vec![false; d.len()];
    for (i, j) in nearest.into_iter().enumerate() {
        if !background[i]
            && wide[i]
            && !narrow[i]
            && let Some(Some(p)) = verified.get(j)
        {
            result[i] =
                d[i] > f32::midpoint(p.near, p.far) && (d[i] - p.near).abs() <= 3. * p.scale;
        }
    }
    Ok(result)
}
