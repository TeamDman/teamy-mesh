//! Geometry VAE attention visits one sorted curve and then restores the
//! original voxel order. Coordinates are unique, so ties indicate bad input.
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

/// Skilling's three-dimensional axes-to-transpose transform, then bit
/// interleaving from the most significant x, y and z bits.
fn distance(mut axes: [u16; 3]) -> u64 {
    for bit in (1..16).rev() {
        let marker = 1 << bit;
        let low = marker - 1;
        for dim in 0..3 {
            if axes[dim] & marker == 0 {
                let exchange = (axes[0] ^ axes[dim]) & low;
                axes[0] ^= exchange;
                axes[dim] ^= exchange;
            } else {
                axes[0] ^= low;
            }
        }
    }
    axes[1] ^= axes[0];
    axes[2] ^= axes[1];
    let mut parity = 0;
    for bit in 1..16 {
        if axes[2] & (1 << bit) != 0 {
            parity ^= (1 << bit) - 1;
        }
    }
    let mut key = 0;
    for bit in (0..16).rev() {
        for axis in axes {
            key = (key << 1) | u64::from(((axis ^ parity) >> bit) & 1);
        }
    }
    key
}

pub(super) fn permutation(
    coords: &[[u16; 3]],
    order: u8,
    cancel: &CancellationScope,
) -> Result<(Vec<i64>, Vec<i64>)> {
    ensure!(
        order < 4 && !coords.is_empty() && coords.len() <= 800_000,
        "Invalid attention partition"
    );
    let mut code = Vec::with_capacity(coords.len());
    for (index, &xyz) in coords.iter().enumerate() {
        if index.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(
            xyz.iter().all(|&n| n < 128),
            "Attention voxel outside input grid"
        );
        let mut axes = xyz;
        if matches!(order, 1 | 3) {
            axes.swap(0, 1);
        }
        if matches!(order, 1 | 2) {
            axes = axes.map(|n| n + 1);
        }
        code.push((distance(axes), index));
    }
    code.sort_unstable();
    let mut forward = Vec::with_capacity(code.len());
    let mut inverse = vec![0_i64; code.len()];
    let mut last = None;
    for (i, (key, index)) in code.into_iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(Some(key) != last, "Duplicate sparse coordinate");
        last = Some(key);
        forward.push(i64::try_from(index)?);
        inverse[index] = i64::try_from(i)?;
    }
    Ok((forward, inverse))
}
