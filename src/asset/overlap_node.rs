use super::overlap_bounds::OverlapBounds;
use eyre::Result;
use std::ops::Range;
use teamy_cancellation::CancellationScope;

#[derive(Debug)]
pub(crate) struct OverlapNode<const D: usize> {
    pub(crate) bounds: OverlapBounds<D>,
    pub(crate) range: Range<usize>,
    pub(crate) next: usize,
}

impl<const D: usize> OverlapNode<D> {
    const LEAF: usize = 8;
    /// Store a balanced tree in traversal order. A rejected subtree jumps to
    /// the node after all of its descendants, with no per-face stack.
    pub(crate) fn append(
        tree: &mut Vec<Self>,
        order: &mut [usize],
        boxes: &[OverlapBounds<D>],
        start: usize,
        cancel: &CancellationScope,
    ) -> Result<()> {
        cancel.bail_if_cancelled()?;
        let mut bounds = boxes[order[0]];
        for (i, &face) in order.iter().enumerate().skip(1) {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            bounds.extend(boxes[face]);
        }
        let pos = tree.len();
        tree.push(Self {
            bounds,
            range: start..start + order.len(),
            next: pos + 1,
        });
        if order.len() > Self::LEAF {
            let axis = bounds.split_axis();
            let half = order.len() / 2;
            order.select_nth_unstable_by(half, |&a, &b| {
                boxes[a]
                    .center(axis)
                    .total_cmp(&boxes[b].center(axis))
                    .then(a.cmp(&b))
            });
            let (left, right) = order.split_at_mut(half);
            Self::append(tree, left, boxes, start, cancel)?;
            Self::append(tree, right, boxes, start + half, cancel)?;
            tree[pos].next = tree.len();
        }
        Ok(())
    }
}
