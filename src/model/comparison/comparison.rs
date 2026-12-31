use eyre::Result;
use eyre::ensure;
use facet::Facet;
use sha2::Digest;
use sha2::Sha256;
use teamy_cancellation::CancellationScope;

/// Error statistics over corresponding little-endian float32 values, including prefix tokens.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct Comparison {
    pub reference_sha256: String,
    pub count: u64,
    pub different: u64,
    pub mean_absolute_error: f64,
    pub root_mean_square_error: f64,
    pub max_absolute_error: f64,
    pub cosine_similarity: Option<f64>,
}

pub(in crate::model) fn values(bytes: &[u8]) -> impl Iterator<Item = f64> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f64::from(f32::from_le_bytes(*x)))
}
impl Comparison {
    /// # Errors
    /// Requires two equally sized, finite raw float32 arrays. Checks cancellation in the reduction.
    pub fn measure(actual: &[u8], reference: &[u8], cancel: &CancellationScope) -> Result<Self> {
        ensure!(
            !actual.is_empty() && actual.len().is_multiple_of(4) && actual.len() == reference.len(),
            "Expected equal, nonempty float32 tensors"
        );
        let count = u32::try_from(actual.len() / 4)?;
        let mut different = 0;
        let (mut total, mut squares, mut peak) = (0.0, 0.0, 0.0_f64);
        let (mut aa, mut ab, mut bb) = (0.0, 0.0, 0.0);
        for (i, (a, b)) in values(actual).zip(values(reference)).enumerate() {
            if i.is_multiple_of(65_536) {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                a.is_finite() && b.is_finite(),
                "Non-finite sample at index {i}"
            );
            let d = (a - b).abs();
            different += u64::from(d > 0.0);
            total += d;
            squares += d * d;
            peak = peak.max(d);
            aa += a * a;
            bb += b * b;
            ab += a * b;
        }
        let scale = f64::from(count);
        let len = (aa * bb).sqrt();
        Ok(Self {
            reference_sha256: format!("{:x}", Sha256::digest(reference)),
            count: count.into(),
            different,
            mean_absolute_error: total / scale,
            root_mean_square_error: (squares / scale).sqrt(),
            max_absolute_error: peak,
            cosine_similarity: (len > 0.0).then(|| (ab / len).clamp(-1.0, 1.0)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Comparison;
    use eyre::Result;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn all_values_count_and_bad_input_is_rejected() -> Result<()> {
        CancellationToken::new().with_scope(|c| -> Result<()> {
            let raw = |a: [f32; 2]| a.map(f32::to_le_bytes).concat();
            let a = raw([1., 2.]);
            let b = raw([1., 4.]);
            let stats = Comparison::measure(&a, &b, &c)?;
            assert_eq!(stats.count, 2);
            assert_eq!(stats.different, 1);
            assert!((stats.mean_absolute_error - 1.).abs() < 1e-12);
            assert!((stats.max_absolute_error - 2.).abs() < 1e-12);
            assert!((stats.root_mean_square_error - 2.0_f64.sqrt()).abs() < 1e-12);
            assert!((stats.cosine_similarity.unwrap() - 9.0 / 85.0_f64.sqrt()).abs() < 1e-12);
            assert_eq!(
                Comparison::measure(&a, &raw([0., 0.]), &c)?.cosine_similarity,
                None
            );
            for invalid in [
                vec![],
                vec![0; 4],
                vec![0; 7],
                raw([1., f32::NAN]),
                raw([1., f32::INFINITY]),
            ] {
                let _ = Comparison::measure(&a, &invalid, &c).expect_err("bad reference");
            }
            Ok(())
        })
    }
}
