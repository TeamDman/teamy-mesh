use super::grid_overlap::Mapping;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Descriptive error statistics, with no rounding, pass/fail threshold or
/// extrapolation to non-overlapping sparse cells.
#[derive(Debug, Clone, Facet, PartialEq)]
pub struct TraceMetrics {
    pub name: String,
    pub values: usize,
    pub equal_values: usize,
    pub reference_rms: f64,
    pub native_rms: f64,
    pub rmse: f64,
    pub mean_absolute_error: f64,
    pub peak_absolute_error: f64,
    pub cosine_similarity: Option<f64>,
    /// Flat float indices in the isolated and native payloads.
    pub peak_offsets: Option<[usize; 2]>,
}
#[derive(Default)]
pub(super) struct Moments {
    n: u32,
    equal: u32,
    xx: f64,
    yy: f64,
    xy: f64,
    square: f64,
    absolute: f64,
    peak: f64,
    location: Option<[usize; 2]>,
}
impl Moments {
    pub(super) fn sample(&mut self, a: f64, b: f64, indices: [usize; 2]) {
        let d = (a - b).abs();
        self.n += 1;
        self.equal += u32::from(d == 0.);
        self.xx += a * a;
        self.yy += b * b;
        self.xy += a * b;
        self.square += d * d;
        self.absolute += d;
        if d > self.peak {
            self.peak = d;
            self.location = Some(indices);
        }
    }
    pub(super) fn finish(self, name: &str) -> Result<TraceMetrics> {
        ensure!(self.n > 0, "No common samples at {name}");
        let count = f64::from(self.n);
        let norm = (self.xx * self.yy).sqrt();
        Ok(TraceMetrics {
            name: name.to_owned(),
            values: usize::try_from(self.n)?,
            equal_values: usize::try_from(self.equal)?,
            reference_rms: (self.xx / count).sqrt(),
            native_rms: (self.yy / count).sqrt(),
            rmse: (self.square / count).sqrt(),
            mean_absolute_error: self.absolute / count,
            peak_absolute_error: self.peak,
            cosine_similarity: (norm > 0.).then(|| (self.xy / norm).clamp(-1., 1.)),
            peak_offsets: self.location,
        })
    }
}

fn finite<'a>(bytes: &'a [u8], cancel: &CancellationScope) -> Result<&'a [[u8; 4]]> {
    let (floats, partial) = bytes.as_chunks::<4>();
    ensure!(
        partial.is_empty() && floats.len() <= 4_199_424,
        "Invalid trace tensor size"
    );
    for block in floats.chunks(65536) {
        cancel.bail_if_cancelled()?;
        ensure!(
            block.iter().all(|v| f32::from_le_bytes(*v).is_finite()),
            "Nonfinite trace value"
        );
    }
    Ok(floats)
}

impl TraceMetrics {
    pub(crate) fn dense(
        name: &str,
        x: &[u8],
        y: &[u8],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(x.len() == y.len(), "Mismatched {name} arrays");
        let mut moments = Moments::default();
        for (i, (a, b)) in finite(x, cancel)?
            .iter()
            .zip(finite(y, cancel)?)
            .enumerate()
        {
            if i % 65536 == 0 {
                cancel.bail_if_cancelled()?;
            }
            moments.sample(
                f64::from(f32::from_le_bytes(*a)),
                f64::from(f32::from_le_bytes(*b)),
                [i, i],
            );
        }
        moments.finish(name)
    }
    pub(super) fn sparse(
        name: &str,
        x: &[u8],
        y: &[u8],
        mapping: &Mapping,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let (grid, rows) = mapping;
        let x = finite(x, cancel)?;
        let y = finite(y, cancel)?;
        ensure!(
            x.len() == 32 * grid.reference_cells && y.len() == 32 * grid.native_cells,
            "Invalid sparse tensor size at {name}"
        );
        let mut moments = Moments::default();
        for ch in 0..32 {
            cancel.bail_if_cancelled()?;
            for &(a, b) in rows {
                let left = ch * grid.reference_cells + a;
                let right = ch * grid.native_cells + b;
                moments.sample(
                    f64::from(f32::from_le_bytes(x[left])),
                    f64::from(f32::from_le_bytes(y[right])),
                    [left, right],
                );
            }
        }
        moments.finish(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::GridOverlap;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn sparse_rows_correspond_by_flattened_xyz_across_all_channels() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut a = vec![0; 32768];
            let mut b = a.clone();
            for i in [1, 5, 19] {
                a[i] = 1;
            }
            for i in [5, 7, 17, 19] {
                b[i] = 1;
            }
            let map = GridOverlap::align(32, &a, &b, &scope)?;
            assert_eq!(map.1, [(1, 0), (2, 3)]);
            assert_eq!(map.0.first_different_xyz, Some([0, 0, 1]));
            assert_eq!(map.0.union_cells, 5);
            let mut x = vec![0; 32 * 3 * 4];
            let mut y = vec![0; 32 * 4 * 4];
            for ch in 0..32 {
                let left = 4 * (ch * 3 + 1);
                let right = 4 * ch * 4;
                x[left..left + 4].copy_from_slice(&2f32.to_le_bytes());
                y[right..right + 4].copy_from_slice(&2f32.to_le_bytes());
            }
            y[508..512].copy_from_slice(&3f32.to_le_bytes());
            let result = TraceMetrics::sparse("shape", &x, &y, &map, &scope)?;
            assert_eq!(result.values, 64);
            assert_eq!(result.equal_values, 63);
            assert_eq!(result.peak_offsets, Some([95, 127]));
            assert!((result.rmse - 0.375).abs() < 1e-12);
            // A NaN in an unshared cell must also invalidate the comparison.
            x[..4].copy_from_slice(&f32::NAN.to_le_bytes());
            let _ = TraceMetrics::sparse("shape", &x, &y, &map, &scope)
                .expect_err("invalid unshared sample");
            b[6] = 2;
            let _ = GridOverlap::align(32, &a, &b, &scope).expect_err("invalid mask");
            Ok(())
        })
    }
    #[test]
    fn undefined_cosine_is_omitted_and_cancellation_propagates() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let stats = TraceMetrics::dense("zero", &[0; 16], &[0; 16], &scope)?;
            assert_eq!(stats.cosine_similarity, None);
            assert_eq!(stats.peak_offsets, None);
            scope.request_cancel("test");
            let _ = TraceMetrics::dense("zero", &[0; 16], &[0; 16], &scope).expect_err("cancelled");
            Ok(())
        })
    }
}
