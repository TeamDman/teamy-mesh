//! Separable, premultiplied RGBA Lanczos-3 with signed Q22 coefficients.
//! Round after each pass, including the alpha plane. The reference encoder
//! sees the cutout in its original color space.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "Crop sizes are bounded by 4096, filtered results are saturated to 8 bits"
)]
use eyre::Result;
use std::array;
use std::f64::consts::PI;
use teamy_cancellation::CancellationScope;

type Pixel = [u8; 4];
const ONE: i64 = 1 << 22;

fn sinc(x: f64) -> f64 {
    if x == 0. {
        1.
    } else {
        (PI * x).sin() / (PI * x)
    }
}

fn taps(n: usize, size: usize) -> Vec<Vec<(usize, i64)>> {
    let zoom = n as f64 / size as f64;
    let step = zoom.max(1.);
    (0..size)
        .map(|i| {
            let center = (i as f64 + 0.5) * zoom;
            let left = (center - 3. * step + 0.5).max(0.) as usize;
            let right = n.min((center + 3. * step + 0.5) as usize);
            let weights = (left..right)
                .map(|j| {
                    let d = (j as f64 + 0.5 - center) / step;
                    if (-3. ..3.).contains(&d) {
                        sinc(d) * sinc(d / 3.)
                    } else {
                        0.
                    }
                })
                .collect::<Vec<_>>();
            let sum = weights.iter().sum::<f64>();
            weights
                .iter()
                .enumerate()
                .map(|(i, v)| (left + i, (v / sum * ONE as f64).round() as i64))
                .collect()
        })
        .collect()
}

fn filter(pixels: &[Pixel], taps: &[(usize, i64)], stride: usize) -> Pixel {
    let mut sum = [ONE / 2; 4];
    for &(index, weight) in taps {
        let p = pixels[index * stride];
        for (v, c) in sum.iter_mut().zip(p) {
            *v += weight * i64::from(c);
        }
    }
    sum.map(|c| (c >> 22).clamp(0, 255) as u8)
}

fn premultiply(mut p: Pixel) -> Pixel {
    let a = u32::from(p[3]);
    for c in &mut p[..3] {
        *c = ((u32::from(*c) * a + 127) / 255) as u8;
    }
    p
}

fn unpremultiply(p: Pixel) -> Pixel {
    let a = u32::from(p[3]);
    array::from_fn(|i| {
        if i == 3 || matches!(a, 0 | 255) {
            p[i]
        } else {
            (255 * u32::from(p[i]) / a).min(255) as u8
        }
    })
}

pub(super) fn resize(
    rows: &[Pixel],
    stride: usize,
    [x, y, w, h]: [usize; 4],
    [width, height]: [usize; 2],
    cancel: &CancellationScope,
) -> Result<Vec<Pixel>> {
    if [w, h] == [width, height] {
        return Ok((y..y + h)
            .flat_map(|j| rows[j * stride + x..j * stride + x + w].iter().copied())
            .collect());
    }
    let cols = taps(w, width);
    let mut buffer = Vec::with_capacity(width * h);
    for j in y..y + h {
        cancel.bail_if_cancelled()?;
        let line = rows[j * stride + x..j * stride + x + w]
            .iter()
            .copied()
            .map(premultiply)
            .collect::<Vec<_>>();
        buffer.extend(cols.iter().map(|c| filter(&line, c, 1)));
    }
    let mut target = Vec::with_capacity(width * height);
    for row in taps(h, height) {
        cancel.bail_if_cancelled()?;
        target.extend((0..width).map(|j| unpremultiply(filter(&buffer[j..], &row, width))));
    }
    Ok(target)
}
