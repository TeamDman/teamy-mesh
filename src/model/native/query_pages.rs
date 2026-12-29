//! Shapes shared by the warp launch and CPU address checks. Long keys
//! are unchanged. Each z slice writes an independently guarded output.
use eyre::Result;
use eyre::ensure;

pub(super) const GUARD: i64 = 256;
const PAGE_ROWS: i64 = 1024;
const MAX_PAGES: i64 = 8;

#[derive(Debug, Copy, Clone)]
pub(super) struct QueryPages {
    pub(super) rows: i64,
    pub(super) count: i64,
}

impl QueryPages {
    /// Keep short tails out of a group. Only the last page may need padding.
    pub(super) fn next(remaining: i64, batched: bool) -> i64 {
        if batched && remaining >= PAGE_ROWS {
            (remaining / PAGE_ROWS).min(MAX_PAGES) * PAGE_ROWS
        } else {
            remaining.min(PAGE_ROWS)
        }
    }

    pub(super) fn check(rows: i64, paired: bool, batched: bool) -> Result<Self> {
        ensure!(rows >= 16 && rows % 16 == 0, "Invalid warp row alignment");
        if rows <= PAGE_ROWS || (!paired && rows <= 4096) {
            return Ok(Self { rows, count: 1 });
        }
        ensure!(
            paired && batched && rows % PAGE_ROWS == 0 && rows <= MAX_PAGES * PAGE_ROWS,
            "Invalid query page group"
        );
        Ok(Self {
            rows: PAGE_ROWS,
            count: rows / PAGE_ROWS,
        })
    }

    /// One device word holds two BF16 channels. Two guards of GUARD
    /// channels each add GUARD words to every page, including the last.
    pub(super) fn pitch_words(self, heads: i64) -> i64 {
        self.rows * heads * 64 + GUARD
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_extra_padding_and_non_paired_groups() -> Result<()> {
        for invalid in [-16, 0, 1, 15, 17, 1040, 8176, 8208, i64::MAX] {
            let _ = QueryPages::check(invalid, true, true)
                .expect_err("Accepted an invalid query group");
        }
        let _ = QueryPages::check(2048, true, false).expect_err("Accepted an invalid query group");
        let _ = QueryPages::check(8192, false, true).expect_err("Accepted an invalid query group");
        assert_eq!(QueryPages::check(4096, false, false)?.count, 1);
        assert_eq!(QueryPages::check(8192, true, true)?.count, 8);
        assert_eq!(QueryPages::next(5277, true), 5120);
        assert_eq!(QueryPages::next(5277, false), 1024);
        Ok(())
    }

    #[test]
    fn head_major_queries_map_to_disjoint_guarded_pages() -> Result<()> {
        for rows in [
            1, 15, 16, 17, 1023, 1024, 1025, 2047, 2048, 4101, 5277, 8191, 8192, 8193, 13_422,
            13_469,
        ] {
            for batched in [false, true] {
                let mut at = 0;
                while at < rows {
                    let count = QueryPages::next(rows - at, batched);
                    assert!((1..=rows - at).contains(&count));
                    let padded = count + (16 - count % 16) % 16;
                    let plan = QueryPages::check(padded, true, batched)?;
                    assert_eq!(padded, plan.rows * plan.count);
                    let pitch = plan.pitch_words(3);
                    let mut seen = vec![false; usize::try_from(3 * padded)?];
                    let mut end = -GUARD;
                    for page in 0..plan.count {
                        for head in 0..3 {
                            for row in 0..plan.rows {
                                let src = (head * plan.count + page) * plan.rows + row;
                                let visited = &mut seen[usize::try_from(src)?];
                                assert!(!*visited);
                                *visited = true;
                                let dst = page * pitch + (head * plan.rows + row) * 64;
                                let gap = if row == 0 && head == 0 { GUARD } else { 0 };
                                assert_eq!(dst, end + gap);
                                end = dst + 64;
                            }
                        }
                    }
                    assert!(seen.into_iter().all(|hit| hit));
                    assert_eq!(end + GUARD, plan.count * pitch);
                    at += count;
                }
                assert_eq!(at, rows);
            }
        }
        Ok(())
    }
}
