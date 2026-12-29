use super::cells::Cells;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use teamy_cancellation::CancellationScope;

// The dual decoder emits up to three oriented pairs per anchor cell.
// Their first indices are monotonically increasing, so a merge suffices.
// Compare the original diagonal and winding after mapping to stable cell IDs.
type Pair = [u32; 6];
/// Identical oriented quadrilateral, split along the other diagonal.
/// The two canonical layouts are emitted directly by the dual decoder.
fn opposite(pair: Pair) -> Pair {
    let [a, b, c, first, _, d] = pair;
    if first == a {
        [a, b, d, d, b, c]
    } else {
        [a, b, d, a, d, c]
    }
}

struct Faces<'a> {
    bytes: &'a [[u8; 24]],
    ids: &'a [u32],
    previous: Option<u32>,
}

fn index(bytes: &[u8; 24]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

impl<'a> Faces<'a> {
    fn new(bytes: &'a [u8], ids: &'a [u32]) -> Result<Self> {
        let (pairs, tail) = bytes.as_chunks::<24>();
        ensure!(
            !pairs.is_empty() && tail.is_empty(),
            "Expected complete triangle pairs"
        );
        Ok(Self {
            bytes: pairs,
            ids,
            previous: None,
        })
    }
    fn anchor(&self) -> Result<u32> {
        self.bytes.first().map_or(Ok(u32::MAX), |chunk| {
            self.ids
                .get(index(chunk) as usize)
                .copied()
                .ok_or_else(|| eyre!("Invalid anchor"))
        })
    }
    fn take(&mut self, id: u32, output: &mut [Pair; 3]) -> Result<usize> {
        let mut count = 0;
        while self.anchor()? == id {
            ensure!(
                count < 3 && self.previous.is_none_or(|old| id > old),
                "Invalid face order or crossing count"
            );
            let mut pair = [0; 6];
            for (dst, word) in pair.iter_mut().zip(self.bytes[0].as_chunks::<4>().0) {
                *dst = *self
                    .ids
                    .get(u32::from_le_bytes(*word) as usize)
                    .ok_or_else(|| eyre!("Invalid face vertex"))?;
            }
            let [p0, p1, p2, q0, q1, q2] = pair;
            ensure!(
                p0 != p1
                    && p0 != p2
                    && p1 != p2
                    && q0 != q1
                    && q0 != q2
                    && q1 != q2
                    && ((p0 == q0 && p2 == q1 && p1 != q2) || (p2 == q0 && p1 == q1 && p0 != q2))
                    && !output[..count].contains(&pair)
                    && !output[..count].contains(&opposite(pair)),
                "Invalid or repeated dual face pair"
            );
            output[count] = pair;
            count += 1;
            self.bytes = &self.bytes[1..];
        }
        if count != 0 {
            self.previous = Some(id);
        }
        Ok(count)
    }
}

pub(super) fn matching(
    cells: &Cells,
    reference: &[u8],
    native: &[u8],
    cancel: &CancellationScope,
) -> Result<(usize, usize)> {
    let mut left = Faces::new(reference, &cells.reference)?;
    let mut right = Faces::new(native, &cells.native)?;
    let mut pairs = 0;
    let mut changed_diagonal = 0;
    let mut groups = 0_usize;
    loop {
        if groups.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        let id = left.anchor()?.min(right.anchor()?);
        if id == u32::MAX {
            return Ok((pairs, changed_diagonal));
        }
        let mut a = [[0; 6]; 3];
        let mut b = [[0; 6]; 3];
        let n = left.take(id, &mut a)?;
        let m = right.take(id, &mut b)?;
        for &pair in &a[..n] {
            if b[..m].contains(&pair) {
                pairs += 1;
            } else if b[..m].contains(&opposite(pair)) {
                changed_diagonal += 1;
            }
        }
        groups += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    fn bytes(rows: [u32; 6]) -> Vec<u8> {
        rows.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn matches_reindexed_faces_but_distinguishes_the_diagonal() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| {
            let cells = Cells {
                reference: vec![0, 1, 2, 3, 4],
                native: vec![0, 2, 3, 4],
                shared: 4,
                differences: [0, 0, 0, 1],
                first: None,
            };
            let left = bytes([0, 2, 3, 0, 3, 4]);
            assert_eq!(
                matching(&cells, &left, &bytes([0, 1, 2, 0, 2, 3]), &cancel)?,
                (1, 0)
            );
            assert_eq!(
                matching(&cells, &left, &bytes([0, 1, 3, 3, 1, 2]), &cancel)?,
                (0, 1)
            );
            let split = bytes([0, 2, 4, 4, 2, 3]);
            assert_eq!(
                matching(&cells, &split, &bytes([0, 1, 2, 0, 2, 3]), &cancel)?,
                (0, 1)
            );
            assert_eq!(
                matching(&cells, &left, &bytes([0, 3, 2, 0, 2, 1]), &cancel)?,
                (0, 0)
            );
            let repeated = [left.clone(), split].concat();
            let _ = matching(&cells, &repeated, &bytes([0, 1, 2, 0, 2, 3]), &cancel).unwrap_err();
            let _ = matching(&cells, &left, &bytes([4, 1, 3, 3, 1, 2]), &cancel).unwrap_err();
            let _ = matching(&cells, &left, &left[..19], &cancel).unwrap_err();
            Ok(())
        })
    }
}
