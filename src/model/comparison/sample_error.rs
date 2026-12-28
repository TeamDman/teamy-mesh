use super::cells;
use super::cells::Cells;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Absolute errors on the union's shared cells, with no clamping or quantization.
#[derive(Facet, Debug, Clone, PartialEq)]
pub struct SampleError {
    pub values: usize,
    pub rmse: f64,
    pub peak: f64,
    pub above_limit: usize,
    pub absolute_limit: f64,
    /// Reference row, native row and component of the first maximum.
    #[facet(default)]
    pub peak_index: Option<[u32; 3]>,
}

fn values<const N: usize>(bytes: &[u8], index: usize) -> [f64; N] {
    let first = index * N * 4;
    let mut values = [0.; N];
    for (out, word) in values
        .iter_mut()
        .zip(bytes[first..first + N * 4].as_chunks::<4>().0)
    {
        *out = f64::from(f32::from_le_bytes(*word));
    }
    values
}

impl SampleError {
    pub(super) fn compare<const N: usize>(
        cells: &Cells,
        a: &[u8],
        b: &[u8],
        limit: f64,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            a.len() == cells.reference.len() * N * 4 && b.len() == cells.native.len() * N * 4,
            "Cell sample count mismatch"
        );
        for bytes in [a, b] {
            for chunk in bytes.chunks(256 * 1024) {
                cancel.bail_if_cancelled()?;
                ensure!(
                    chunk
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|word| f32::from_le_bytes(*word).is_finite()),
                    "Nonfinite decoder output"
                );
            }
        }
        let mut squares = 0.;
        let mut peak = 0.0_f64;
        let mut above_limit = 0;
        let mut peak_index = None;
        cells::shared(&cells.reference, &cells.native, cancel, |x, y| {
            for (channel, (a, b)) in values::<N>(a, x)
                .into_iter()
                .zip(values::<N>(b, y))
                .enumerate()
            {
                let diff = (a - b).abs();
                if diff > peak {
                    peak = diff;
                    peak_index = Some([
                        u32::try_from(x)?,
                        u32::try_from(y)?,
                        u32::try_from(channel)?,
                    ]);
                }
                above_limit += usize::from(diff > limit);
                squares += diff * diff;
            }
            Ok(())
        })?;
        let values = cells.shared * N;
        ensure!(values > 0, "No shared output samples");
        Ok(Self {
            values,
            rmse: (squares / f64::from(u32::try_from(values)?)).sqrt(),
            peak,
            above_limit,
            absolute_limit: limit,
            peak_index,
        })
    }
}
