//! Integer RGBA interpolation for the reference canvas. Dimensions have
//! already passed `SourceImage` (at most 4096) or are subregions of a 1024 grid.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "Image coordinates are bounded by 4096 and all component results lie in 0..=255"
)]
use eyre::Result;
use std::array;
use teamy_cancellation::CancellationScope;

type Pixel = [u8; 4];
type Tap = (usize, usize, u32, u32);

/// The initial resize uses half-pixel centres. Enlarging a recentered crop
/// instead uses overlap with the next source cell. Quantize weights to Q11.
fn line(source: usize, target: usize, area: bool, horizontal: bool) -> Vec<Tap> {
    let inverse = target as f64 / source as f64;
    let scale = 1. / inverse;
    (0..target)
        .map(|x| {
            let (base, mut fraction) = if area {
                let pixel = (x as f64 * scale).floor();
                let offset = ((x + 1) as f64 - (pixel + 1.) * inverse) as f32;
                (pixel as isize, offset.max(0.).fract())
            } else {
                let pixel = ((x as f64 + 0.5) * scale - 0.5) as f32;
                (pixel.floor() as isize, pixel - pixel.floor())
            };
            let last = source.cast_signed() - 1;
            if horizontal && (base < 0 || base >= last) {
                fraction = 0.;
            }
            let left = base.clamp(0, last) as usize;
            let right = (base + 1).clamp(0, last) as usize;
            (
                left,
                right,
                ((1. - fraction) * 2048.).round_ties_even() as u32,
                (fraction * 2048.).round_ties_even() as u32,
            )
        })
        .collect()
}

pub(super) fn resize(
    pixels: &[Pixel],
    [width, height]: [usize; 2],
    [w, h]: [usize; 2],
    area: bool,
    cancel: &CancellationScope,
) -> Result<Vec<Pixel>> {
    cancel.bail_if_cancelled()?;
    if width == w && height == h {
        return Ok(pixels.to_vec());
    }
    if area && width >= w && height >= h {
        return shrink(pixels, [width, height], [w, h], cancel);
    }
    let xs = line(width, w, area, true);
    let ys = line(height, h, area, false);
    let mut out = Vec::with_capacity(w * h);
    for (top, bottom, beta0, beta1) in ys {
        cancel.bail_if_cancelled()?;
        for &(left, right, alpha0, alpha1) in &xs {
            let channels = array::from_fn(|c| {
                let row = |y: usize| {
                    let a = u32::from(pixels[y * width + left][c]);
                    let b = u32::from(pixels[y * width + right][c]);
                    (a * alpha0 + b * alpha1) >> 4
                };
                // Match the two separate high-word products of the uint8 path.
                let upper = (row(top) * beta0) >> 16;
                let lower = (row(bottom) * beta1) >> 16;
                ((upper + lower + 2) >> 2) as u8
            });
            out.push(channels);
        }
    }
    Ok(out)
}

/// A crop can also be slightly larger than the object target. Integrate the
/// normalized cover of each contributing source pixel, horizontally first.
fn coverage(source: usize, target: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = 1. / (target as f64 / source as f64);
    (0..target)
        .map(|x| {
            let begin = x as f64 * scale;
            let end = (begin + scale).min(source as f64);
            let cell = scale.min(source as f64 - begin);
            (begin.floor() as usize..end.ceil() as usize)
                .filter_map(|i| {
                    let span = end.min((i + 1) as f64) - begin.max(i as f64);
                    (span > 0.001).then_some((i, (span.min(cell) / cell) as f32))
                })
                .collect()
        })
        .collect()
}

fn shrink(
    pixels: &[Pixel],
    [width, height]: [usize; 2],
    [w, h]: [usize; 2],
    cancel: &CancellationScope,
) -> Result<Vec<Pixel>> {
    let cols = coverage(width, w);
    let rows = coverage(height, h);
    let mut out = Vec::with_capacity(w * h);
    for ys in &rows {
        cancel.bail_if_cancelled()?;
        for xs in &cols {
            out.push(array::from_fn(|c| {
                let mut value = 0_f32;
                for &(y, beta) in ys {
                    let mut row = 0_f32;
                    for &(x, alpha) in xs {
                        row += f32::from(pixels[y * width + x][c]) * alpha;
                    }
                    value += row * beta;
                }
                value.round_ties_even().clamp(0., 255.) as u8
            }));
        }
    }
    Ok(out)
}
