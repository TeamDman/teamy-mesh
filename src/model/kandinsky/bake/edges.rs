//! L1 Sobel, quantized nonmaximum suppression and 8-connected hysteresis.
//! The two depth paths deliberately quantize in opposite order.
use super::VIEW;
use eyre::Result;
use teamy_cancellation::CancellationScope;

pub(super) fn neighbors(index: usize, side: usize, r: usize) -> impl Iterator<Item = usize> {
    let x = index % side;
    let y = index / side;
    let left = x.saturating_sub(r);
    let right = (x + r).min(side - 1);
    (y.saturating_sub(r)..=(y + r).min(side - 1))
        .flat_map(move |j| (left..=right).map(move |i| j * side + i))
}

/// A square dilation expressed as vertical and horizontal running counts.
/// Outside the image is empty, including when eroding the subject via its inverse.
pub(super) fn grow(input: &[bool], radius: usize) -> Vec<bool> {
    let mut result = vec![false; input.len()];
    let mut columns = [0_u16; VIEW];
    for row in 0..VIEW {
        if row == 0 {
            for j in 0..radius {
                for (x, total) in columns.iter_mut().enumerate() {
                    *total += u16::from(input[j * VIEW + x]);
                }
            }
        }
        for (x, total) in columns.iter_mut().enumerate() {
            if row + radius < VIEW {
                *total += u16::from(input[(row + radius) * VIEW + x]);
            }
            if row > radius {
                *total -= u16::from(input[(row - radius - 1) * VIEW + x]);
            }
        }
        let mut sum = columns[..radius].iter().sum::<u16>();
        for x in 0..VIEW {
            if x + radius < VIEW {
                sum += columns[x + radius];
            }
            if x > radius {
                sum -= columns[x - radius - 1];
            }
            result[row * VIEW + x] = sum > 0;
        }
    }
    result
}

fn sobel(raw: &[u8], i: usize) -> [i32; 2] {
    let x = i % VIEW;
    let y = i / VIEW;
    let left = x.saturating_sub(1);
    let right = (x + 1).min(VIEW - 1);
    let above = y.saturating_sub(1) * VIEW;
    let row = y * VIEW;
    let below = (y + 1).min(VIEW - 1) * VIEW;
    let pixel = |j: usize| i32::from(raw[j]);
    [
        pixel(above + right) - pixel(above + left)
            + 2 * (pixel(row + right) - pixel(row + left))
            + pixel(below + right)
            - pixel(below + left),
        pixel(below + left) - pixel(above + left)
            + 2 * (pixel(below + x) - pixel(above + x))
            + pixel(below + right)
            - pixel(above + right),
    ]
}

pub(super) fn canny(raw: &[u8], cancel: &CancellationScope) -> Result<Vec<bool>> {
    let count = VIEW * VIEW;
    let mut gradients = Vec::with_capacity(count);
    let mut strength = vec![0; (VIEW + 2) * (VIEW + 2)];
    let stride = VIEW + 2;
    for i in 0..count {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        let [dx, dy] = sobel(raw, i);
        gradients.push([dx, dy]);
        strength[(i / VIEW + 1) * stride + i % VIEW + 1] = dx.abs() + dy.abs();
    }
    let mut weak = vec![false; count];
    let mut active = Vec::new();
    for (i, [dx, dy]) in gradients.into_iter().enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        let j = (i / VIEW + 1) * stride + i % VIEW + 1;
        let mag = strength[j];
        if mag <= 5 {
            continue;
        }
        let x = dx.abs();
        let y = dy.abs() << 15;
        let lower = x * 13_573; // tan(22.5°) in Q15.
        let keep = if y < lower {
            mag > strength[j - 1] && mag >= strength[j + 1]
        } else if y > lower + (x << 16) {
            mag > strength[j - stride] && mag >= strength[j + stride]
        } else {
            let axis = if (dx ^ dy) < 0 {
                stride - 1
            } else {
                stride + 1
            };
            mag > strength[j - axis] && mag > strength[j + axis]
        };
        if keep {
            if mag > 25 {
                active.push(i);
            } else {
                weak[i] = true;
            }
        }
    }
    let mut result = vec![false; count];
    while let Some(i) = active.pop() {
        result[i] = true;
        for j in neighbors(i, VIEW, 1) {
            if weak[j] {
                active.push(j);
                weak[j] = false;
            }
        }
    }
    Ok(result)
}
