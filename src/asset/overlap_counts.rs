use super::overlap_kind::OverlapKind;
use facet::Facet;

/// A pair counts once. Face numbers refer to the original GLB primitive.
/// Bounds rejection does not count as a full triangle-pair test.
#[derive(Clone, Debug, Default, Facet, PartialEq, Eq)]
pub struct OverlapCounts {
    /// False means the search stopped at a work limit. Counts are lower bounds.
    pub complete: bool,
    /// Nondegenerate triangles whose searches completed.
    pub examined_triangles: usize,
    pub skipped_degenerate: usize,
    pub tested_pairs: u64,
    pub overlapping_pairs: u64,
    /// The subset lying in the same plane. Always zero for the UV pass.
    pub coplanar_pairs: u64,
    pub affected_triangles: usize,
    /// Up to 12 distinct pairs with ascending zero-based face IDs.
    pub examples: Vec<[usize; 2]>,
}

impl OverlapCounts {
    pub(super) fn hit(&mut self, seen: &mut [bool], left: usize, right: usize, kind: OverlapKind) {
        self.overlapping_pairs += 1;
        self.coplanar_pairs += u64::from(kind == OverlapKind::Coplanar);
        for i in [left, right] {
            if !seen[i] {
                seen[i] = true;
                self.affected_triangles += 1;
            }
        }
        let pair = [left.min(right), left.max(right)];
        let first = self.examples.partition_point(|v| *v < pair);
        if first < 12 {
            self.examples.insert(first, pair);
            self.examples.truncate(12);
        }
    }
}
