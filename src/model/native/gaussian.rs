//! Portable float32 Box–Muller transform for the optional BF16 recipe.
//! The uniform stream still comes from the seeded CPU generator in `LibTorch`.
//! Altered implementation in Rust, using scalar operations and explicit
//! fused steps. Coefficients and reduction are adapted from the Cephes
//! approximations in the installed `ATen/native/cpu/avx_mathfun.h`.
//! Original notice follows.
/*
   AVX implementation of sin, cos, sincos, exp and log

   Based on "sse_mathfun.h", by Julien Pommier
   http://gruntthepeon.free.fr/ssemath/

   Copyright (C) 2012 Giovanni Garberoglio
   Interdisciplinary Laboratory for Computational Science (LISC)
   Fondazione Bruno Kessler and University of Trento
   via Sommarive, 18
   I-38123 Trento (Italy)

  This software is provided 'as-is', without any express or implied
  warranty.  In no event will the authors be held liable for any damages
  arising from the use of this software.

  Permission is granted to anyone to use this software for any purpose,
  including commercial applications, and to alter it and redistribute it
  freely, subject to the following restrictions:

  1. The origin of this software must not be misrepresented; you must not
     claim that you wrote the original software. If you use this software
     in a product, an acknowledgment in the product documentation would be
     appreciated but is not required.
  2. Altered source versions must be plainly marked as such, and must not be
     misrepresented as being the original software.
  3. This notice may not be removed or altered from any source distribution.

  (this is the zlib license)
*/

use eyre::Result;
use eyre::ensure;
use std::f32::consts::FRAC_1_SQRT_2;
use std::f32::consts::FRAC_2_PI;
use std::f32::consts::TAU;
use teamy_cancellation::CancellationScope;

// Exact f32 constants avoid a second rounding in the source representation.
const LOG: [f32; 9] = [
    f32::from_bits(0x3d90_21bb),
    f32::from_bits(0xbdeb_d1b8),
    f32::from_bits(0x3def_251a),
    f32::from_bits(0xbdfe_5d4f),
    f32::from_bits(0x3e11_e9bf),
    f32::from_bits(0xbe2a_ae50),
    f32::from_bits(0x3e4c_ceac),
    f32::from_bits(0xbe7f_fffc),
    f32::from_bits(0x3eaa_aaaa),
];
const LOG_LOW: f32 = f32::from_bits(0xb95e_8083);
const LOG_HIGH: f32 = f32::from_bits(0x3f31_8000);
const REDUCE: [f32; 3] = [
    f32::from_bits(0xbf49_0000),
    f32::from_bits(0xb97d_a000),
    f32::from_bits(0xb322_2169),
];
const SINE: [f32; 3] = [
    f32::from_bits(0xb94c_a1f9),
    f32::from_bits(0x3c08_839e),
    f32::from_bits(0xbe2a_aaa3),
];
const COSINE: [f32; 3] = [
    f32::from_bits(0x37cc_f5ce),
    f32::from_bits(0xbab6_061a),
    f32::from_bits(0x3d2a_aaa5),
];

fn polynomial(x: f32, coefficients: &[f32]) -> f32 {
    coefficients[1..]
        .iter()
        .fold(coefficients[0], |result, &next| result.mul_add(x, next))
}

/// `input` is one minus a uniform with 24 significant bits and lies in
/// [2^-24, 1]. No subnormal input reaches the exponent reduction.
fn radius(input: f32) -> Result<f32> {
    let bits = input.to_bits();
    let fraction = f32::from_bits(0x3f00_0000 | (bits & 0x007f_ffff));
    let mut exponent = f32::from(u16::try_from(bits >> 23)?) - 126.;
    let mut x = fraction - 1.;
    if fraction < FRAC_1_SQRT_2 {
        exponent -= 1.;
        x += fraction;
    }
    let z = x * x;
    let tail = (polynomial(x, &LOG) * x).mul_add(z, exponent * LOG_LOW);
    let log = (x + (tail - z * 0.5)) + exponent * LOG_HIGH;
    Ok((-2. * log).sqrt())
}

fn direction(phase: f32) -> (f32, f32) {
    let angle = TAU * phase;
    let quadrant = (angle * FRAC_2_PI).round();
    let octant = quadrant * 2.;
    let x = REDUCE.iter().fold(angle, |residual, &correction| {
        residual + octant * correction
    });
    let z = x * x;
    let sin = (polynomial(z, &SINE) * z).mul_add(x, x);
    let cos = 1. + (polynomial(z, &COSINE) * z).mul_add(z, -0.5 * z);
    if !(0.5..=3.5).contains(&quadrant) {
        (cos, sin)
    } else if quadrant < 1.5 {
        (-sin, cos)
    } else if quadrant < 2.5 {
        (-cos, -sin)
    } else {
        (sin, -cos)
    }
}

/// Every Mesh sample has 32 channels. The interleaving restarts for each
/// 16-element group in contiguous channel-major order, across row boundaries.
pub(super) fn transform(values: &mut [f32], cancel: &CancellationScope) -> Result<()> {
    ensure!(
        !values.is_empty() && values.len().is_multiple_of(16),
        "Incomplete Gaussian packet"
    );
    for block in values.chunks_mut(16384) {
        cancel.bail_if_cancelled()?;
        ensure!(
            block.iter().all(|v| (0.0..1.0).contains(v)),
            "Uniform draw outside [0, 1)"
        );
        for group in block.as_chunks_mut::<16>().0 {
            let (radial, angular) = group.split_at_mut(8);
            for (a, b) in radial.iter_mut().zip(angular) {
                let r = radius(1. - *a)?;
                let (cosine, sine) = direction(*b);
                // The reference adds a positive zero after the product.
                *a = r * cosine + 0.;
                *b = r * sine + 0.;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn quadrants_and_extremes_preserve_pair_order() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut values = [0_f32; 32];
            for group in values.as_chunks_mut::<16>().0 {
                group[..8].fill(0.5);
                group[8..].copy_from_slice(&[0., 0.25, 0.5, 0.75, 0.125, 0.375, 0.625, 0.875]);
            }
            transform(&mut values, &scope)?;
            assert!(
                values[..16]
                    .iter()
                    .zip(&values[16..])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let r = (2_f32.ln() * 2.).sqrt();
            for (k, sign) in [(0, 1.), (2, -1.), (9, 1.), (11, -1.)] {
                assert!((values[k] - sign * r).abs() < 2e-6);
            }
            for (a, b) in values[..8].iter().zip(&values[8..16]) {
                assert!((a.hypot(*b) - r).abs() < 2e-6);
            }
            values.fill(0.);
            values[1] = 1. - 1. / 16_777_216.;
            transform(&mut values, &scope)?;
            assert_eq!(values[0].to_bits(), 0);
            assert!(values[1].is_finite() && values[1] > 5.);
            Ok(())
        })
    }
    #[test]
    fn guard_uniform_domain_alignment_and_cancellation() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            for invalid in [1., -1., f32::NAN, f32::INFINITY] {
                let _ = transform(&mut [invalid; 16], &scope).expect_err("invalid uniform");
            }
            let _ = transform(&mut [0.; 17], &scope).expect_err("partial group");
            scope.request_cancel("test");
            let _ = transform(&mut [0.; 16], &scope).expect_err("cancelled");
            Ok(())
        })
    }
}
