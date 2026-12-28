//! Compare the `DINOv3` features stored on disk and the effect of the exact
//! round-to-nearest-even input conversion used by the optional bf16 sampler.
use super::trace_comparison::capture;
use super::trace_metrics::Moments;
use super::trace_metrics::TraceMetrics;
use crate::file_io;
use eyre::Result;
use eyre::bail;
use eyre::ensure;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

const WIDTH: usize = 1024;
const PREFIX: usize = 5;
const ROW: usize = WIDTH * 4;
const DINO_512: usize = (32 * 32 + PREFIX) * ROW;
const DINO_1024: usize = (64 * 64 + PREFIX) * ROW;

/// The bfloat16 comparison rounds both inputs, then widens back to f32 before
/// measuring. It makes no assumption about a particular reference model dtype.
#[derive(Debug, Facet, PartialEq)]
pub struct TraceConditionComparison {
    pub reference_glb_sha256: String,
    pub reference_sha256: String,
    pub native_sha256: String,
    pub side: usize,
    pub tokens: usize,
    pub prefix_tokens: usize,
    pub raw_f32: TraceMetrics,
    pub rounded_bf16: TraceMetrics,
    pub different_bf16_prefix_tokens: usize,
    pub different_bf16_patches: usize,
}

// The discarded half has 16 bits. The retained low bit breaks midpoint
// ties toward the even neighbour. Nonfinite inputs and overflows are refused.
fn rounded(value: f32) -> Result<f32> {
    ensure!(value.is_finite(), "Nonfinite conditioning component");
    let raw = value.to_bits();
    let bias = 0x7fff + ((raw >> 16) & 1);
    let result = f32::from_bits((raw + bias) & 0xffff_0000);
    ensure!(result.is_finite(), "Conditioning component overflows bf16");
    Ok(result)
}

impl TraceConditionComparison {
    /// Read a saved native 512 or 1024 conditioning tensor and compare with
    /// the matching input to the pinned synthetic reference session.
    ///
    /// # Errors
    /// Rejects an invalid reference, other shapes, nonfinite inputs, values
    /// that overflow bfloat16, read failures or cancellation.
    pub fn measure(
        reference: &Path,
        conditioning: &Path,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let (glb, data) = capture(reference, cancel)?;
        let native = file_io::read_limited(conditioning, DINO_1024, cancel)?;
        let index = match native.len() {
            DINO_512 => 0,
            DINO_1024 => 1,
            _ => {
                bail!("Expected contiguous [1, 1029 or 4101, 1024] f32 conditioning");
            }
        };
        Self::compare(glb, data.bytes(index), &native, cancel)
    }

    fn compare(
        reference_glb_sha256: String,
        reference: &[u8],
        native: &[u8],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            reference.len() == native.len(),
            "Conditioning size mismatch"
        );
        let side = match reference.len() {
            DINO_512 => 512,
            DINO_1024 => 1024,
            _ => {
                bail!("Unexpected DINOv3 feature shape");
            }
        };
        let mut raw = Moments::default();
        let mut narrowed = Moments::default();
        let mut counts = [0, 0];
        for (token, (a, b)) in reference
            .as_chunks::<ROW>()
            .0
            .iter()
            .zip(native.as_chunks::<ROW>().0)
            .enumerate()
        {
            cancel.bail_if_cancelled()?;
            let mut changed = false;
            for (channel, (&x, &y)) in a
                .as_chunks::<4>()
                .0
                .iter()
                .zip(b.as_chunks::<4>().0)
                .enumerate()
            {
                let (x, y) = (f32::from_le_bytes(x), f32::from_le_bytes(y));
                let (left, right) = (rounded(x)?, rounded(y)?);
                let index = [token * WIDTH + channel; 2];
                raw.sample(f64::from(x), f64::from(y), index);
                narrowed.sample(f64::from(left), f64::from(right), index);
                changed |= (left - right).abs() > 0.0;
            }
            counts[usize::from(token >= PREFIX)] += usize::from(changed);
        }
        Ok(Self {
            reference_glb_sha256,
            reference_sha256: file_io::digest(reference, cancel)?,
            native_sha256: file_io::digest(native, cancel)?,
            side,
            tokens: reference.len() / ROW,
            prefix_tokens: PREFIX,
            raw_f32: raw.finish("conditioning-f32")?,
            rounded_bf16: narrowed.finish("conditioning-bf16")?,
            different_bf16_prefix_tokens: counts[0],
            different_bf16_patches: counts[1],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn round_to_even_handles_both_signs_boundaries_and_invalid_inputs() -> Result<()> {
        for sign in [0, 0x8000_0000] {
            for (raw, expected) in [
                (0x0000_8000, 0),
                (0x0000_8001, 0x0001_0000),
                (0x007f_8000, 0x0080_0000),
                (0x3f80_8000, 0x3f80_0000),
                (0x3f81_8000, 0x3f82_0000),
                (0x3fff_ffff, 0x4000_0000),
            ] {
                assert_eq!(
                    rounded(f32::from_bits(raw | sign))?.to_bits(),
                    expected | sign
                );
            }
        }
        for bad in [f32::INFINITY, f32::NAN, f32::MIN, f32::MAX] {
            let _ = rounded(bad).expect_err("Nonfinite or oversized bfloat16 value accepted");
        }
        Ok(())
    }

    #[test]
    fn distinguish_prefix_and_patch_counts_after_rounding() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let original = 1.0_f32.to_le_bytes().repeat(DINO_512 / 4);
            let mut candidate = original.clone();
            for (i, value) in [
                (0, 1.01_f32),
                (4, 1.02),
                (ROW, 1.0001),
                (DINO_512 - 4, 1.125),
            ] {
                candidate[i..i + 4].copy_from_slice(&value.to_le_bytes());
            }
            let measure =
                || TraceConditionComparison::compare(String::new(), &original, &candidate, &scope);
            let result = measure()?;
            assert_eq!(result.tokens, 1029);
            assert_eq!(result.raw_f32.equal_values, DINO_512 / 4 - 4);
            assert_eq!(result.rounded_bf16.equal_values, DINO_512 / 4 - 3);
            assert_eq!(result.different_bf16_prefix_tokens, 1);
            assert_eq!(result.different_bf16_patches, 1);
            assert_eq!(
                result.rounded_bf16.peak_offsets,
                Some([DINO_512 / 4 - 1; 2])
            );
            scope.request_cancel("feature comparison");
            let _ = measure().expect_err("Cancelled comparison succeeded");
            Ok(())
        })
    }

    #[cfg(feature = "native-encoder")]
    #[test]
    fn all_finite_exponents_and_ties_match_libtorch_cpu() -> Result<()> {
        use tch::Kind;
        use tch::Tensor;
        let inputs = (0..=u32::from(u16::MAX))
            .filter(|top| (top & 0x7f80) != 0x7f80)
            .flat_map(|top| {
                [0, 0x7fff, 0x8000, 0x8001, 0xffff].map(|lo| f32::from_bits((top << 16) | lo))
            })
            .collect::<Vec<_>>();
        let rows = Tensor::f_from_slice(&inputs)?
            .f_to_kind(Kind::BFloat16)?
            .f_to_kind(Kind::Float)?;
        let mut output = vec![0_f32; inputs.len()];
        rows.f_copy_data(&mut output, inputs.len())?;
        for (input, torch) in inputs.into_iter().zip(output) {
            if torch.is_finite() {
                assert_eq!(rounded(input)?.to_bits(), torch.to_bits());
            } else {
                let _ = rounded(input).expect_err("Expected bfloat16 overflow");
            }
        }
        Ok(())
    }
}
