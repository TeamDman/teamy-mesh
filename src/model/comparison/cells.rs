use crate::model::DecodeReport;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

// Each ID is a root's ordinal in the common input mask followed by three
// bits per refinement. Parent-major generation makes the IDs sorted.
pub(super) struct Cells {
    pub reference: Vec<u32>,
    pub native: Vec<u32>,
    pub shared: usize,
    pub differences: [usize; 4],
    pub first: Option<[u32; 3]>,
}

fn next(parents: &[u32], flags: &[u8], cancel: &CancellationScope) -> Result<Vec<u32>> {
    ensure!(parents.len() == flags.len(), "Invalid parent count");
    let mut result = Vec::with_capacity(parents.len());
    for (i, (&parent, &mask)) in parents.iter().zip(flags).enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        let mut pending = mask;
        while pending != 0 {
            ensure!(
                result.len() < DecodeReport::MAX_OUTPUT_CELLS,
                "Too many child cells"
            );
            result.push((parent << 3) | pending.trailing_zeros());
            pending &= pending - 1;
        }
    }
    ensure!(!result.is_empty(), "Empty subdivision");
    Ok(result)
}

impl Cells {
    pub fn read(
        reference: [&[u8]; 4],
        native: &[Vec<u8>],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let count = u32::try_from(reference[0].len())?;
        ensure!(
            (1..=32768).contains(&count) && native.len() == 4,
            "Invalid subdivision roots"
        );
        let mut a: Vec<u32> = (0..count).collect();
        let mut b = a.clone();
        let mut differences = [0; 4];
        let mut first = None;
        for (i, (&left, right)) in reference.iter().zip(native).enumerate() {
            ensure!(
                left.len() == a.len() && right.len() == b.len(),
                "Invalid subdivision length at level {i}"
            );
            shared(&a, &b, cancel, |x, y| {
                let changed = left[x] ^ right[y];
                if changed != 0 {
                    differences[i] += changed.count_ones() as usize;
                    if first.is_none() {
                        first = Some([
                            u32::try_from(i)?,
                            u32::try_from(x)?,
                            changed.trailing_zeros(),
                        ]);
                    }
                }
                Ok(())
            })?;
            a = next(&a, left, cancel)?;
            b = next(&b, right, cancel)?;
        }
        let shared = shared(&a, &b, cancel, |_, _| Ok(()))?;
        ensure!(shared > 0, "The decoders have no shared final cells");
        Ok(Self {
            reference: a,
            native: b,
            shared,
            differences,
            first,
        })
    }
}

pub(super) fn shared(
    a: &[u32],
    b: &[u32],
    cancel: &CancellationScope,
    mut emit: impl FnMut(usize, usize) -> Result<()>,
) -> Result<usize> {
    let mut j = 0;
    let mut count = 0;
    for (i, &id) in a.iter().enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        while j < b.len() && b[j] < id {
            if j.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            j += 1;
        }
        if j < b.len() && b[j] == id {
            emit(i, j)?;
            j += 1;
            count += 1;
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn missing_middle_branch_does_not_shift_the_remaining_rows() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| {
            let reference = [&[7_u8][..], &[1, 4, 2], &[4, 2, 8], &[2, 1, 4]];
            let native = [vec![5_u8], vec![1, 2], vec![4, 8], vec![2, 4]];
            let cells = Cells::read(reference, &native, &cancel)?;
            assert_eq!(cells.differences, [1, 0, 0, 0]);
            assert_eq!(cells.first, Some([0, 0, 1]));
            assert_eq!(cells.shared, 2);
            assert_eq!(cells.native, [cells.reference[0], cells.reference[2]]);
            let broken = [vec![5_u8], vec![1], vec![4, 8], vec![2, 4]];
            assert!(Cells::read(reference, &broken, &cancel).is_err());
            Ok(())
        })
    }
}
