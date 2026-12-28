use super::ABSOLUTE_LIMIT;
use super::cells::Cells;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Signed values at the maximum absolute discrepancy, mapped back to the
/// original cell. Channel and token numbers are zero based.
#[derive(Debug, Facet, PartialEq)]
pub struct FlowDifference {
    pub channel: usize,
    pub token: usize,
    pub xyz: [usize; 3],
    pub reference: f32,
    pub native: f32,
}

pub(super) struct Locations {
    pub count: usize,
    pub affected: usize,
    pub first: Option<[usize; 3]>,
    pub last: Option<[usize; 3]>,
    pub peak: Option<FlowDifference>,
}

impl Locations {
    pub fn locate(
        cells: &Cells,
        reference: &[u8],
        native: &[u8],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let n = cells.rows.len();
        ensure!(
            n > 0 && reference.len() == n * 32 * 4 && native.len() == reference.len(),
            "Expected 32 channels per matched token"
        );
        let mut changed = vec![false; n];
        let mut count = 0;
        let mut peak = None;
        let mut maximum = 0.;
        for (i, (&x, &y)) in reference
            .as_chunks::<4>()
            .0
            .iter()
            .zip(native.as_chunks::<4>().0)
            .enumerate()
        {
            if i % 65536 == 0 {
                cancel.bail_if_cancelled()?;
            }
            let reference = f32::from_le_bytes(x);
            let native = f32::from_le_bytes(y);
            let error = (f64::from(reference) - f64::from(native)).abs();
            ensure!(error.is_finite(), "Invalid trajectory component");
            if error > ABSOLUTE_LIMIT {
                changed[i % n] = true;
                count += 1;
            }
            if error > maximum {
                maximum = error;
                let token = i % n;
                peak = Some(FlowDifference {
                    channel: i / n,
                    token,
                    xyz: cells.xyz(token),
                    reference,
                    native,
                });
            }
        }
        let first = changed
            .iter()
            .position(|&b| b)
            .map(|token| cells.xyz(token));
        let last = changed
            .iter()
            .rposition(|&b| b)
            .map(|token| cells.xyz(token));
        Ok(Self {
            count,
            affected: changed.iter().filter(|&&b| b).count(),
            first,
            last,
            peak,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn locate_multiple_channels_in_one_cell_and_the_peak_in_another() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let cells = Cells {
                side: 32,
                rows: vec![0, 1025, 2180, 32767],
            };
            let reference = vec![0; 4 * 32 * 4];
            let mut native = reference.clone();
            for (channel, token, value) in [
                (0, 1, 0.001_f32),
                (3, 1, -0.02),
                (4, 2, 0.0001),
                (31, 3, -0.03),
            ] {
                let i = (channel * 4 + token) * 4;
                native[i..i + 4].copy_from_slice(&value.to_le_bytes());
            }
            let delta = Locations::locate(&cells, &reference, &native, &scope)?;
            assert_eq!((delta.count, delta.affected), (3, 2));
            assert_eq!(delta.first, Some([1, 0, 1]));
            assert_eq!(delta.last, Some([31, 31, 31]));
            let peak = delta.peak.expect("a peak");
            assert_eq!((peak.channel, peak.token, peak.xyz), (31, 3, [31, 31, 31]));
            let same = Locations::locate(&cells, &reference, &reference, &scope)?;
            assert!(same.peak.is_none() && same.first.is_none() && same.last.is_none());
            native[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(Locations::locate(&cells, &reference, &native, &scope).is_err());
            scope.request_cancel("trajectory");
            assert!(Locations::locate(&cells, &reference, &reference, &scope).is_err());
            Ok(())
        })
    }
}
