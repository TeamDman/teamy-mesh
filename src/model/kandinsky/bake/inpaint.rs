//! Process each connected UV region in its own bounding rectangle.
//! Preserve all observed bytes and only copy the holes back to the atlas.
use super::Pixel;
use super::SIZE;
use super::front::Front;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

struct Patch {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
    fixed: bool,
    missing: bool,
}
impl Patch {
    fn new() -> Self {
        Self {
            left: SIZE,
            top: SIZE,
            right: 0,
            bottom: 0,
            fixed: false,
            missing: false,
        }
    }
    fn add(&mut self, p: usize, known: bool) {
        let x = p % SIZE;
        let y = p / SIZE;
        self.left = self.left.min(x);
        self.right = self.right.max(x + 1);
        self.top = self.top.min(y);
        self.bottom = self.bottom.max(y + 1);
        self.fixed |= known;
        self.missing |= !known;
    }
    fn ids(&self) -> impl Iterator<Item = usize> + '_ {
        (self.top..self.bottom).flat_map(|y| (self.left..self.right).map(move |x| y * SIZE + x))
    }
}
pub(super) fn local(
    pixels: &mut [Pixel],
    known: &mut [bool],
    labels: &[u32],
    count: u32,
    cancel: &CancellationScope,
) -> Result<usize> {
    let mut patches: Vec<_> = (0..=count).map(|_| Patch::new()).collect();
    for (i, &id) in labels.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        if id != 0 {
            patches[id as usize].add(i, known[i]);
        }
    }
    let mut visited = 0;
    let mut filled = 0;
    for (id, patch) in patches.into_iter().enumerate() {
        if id.is_multiple_of(128) {
            cancel.bail_if_cancelled()?;
        }
        if !patch.fixed || !patch.missing {
            continue;
        }
        let width = patch.right - patch.left;
        let n = width * (patch.bottom - patch.top);
        visited += n;
        ensure!(
            visited <= SIZE * SIZE * 8,
            "Overlapping UV regions exceed local fill budget"
        );
        let mut block = Vec::with_capacity(n);
        let mut mask = Vec::with_capacity(n);
        for (i, p) in patch.ids().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let member = labels[p] as usize == id;
            mask.push(member && known[p]);
            block.push(if member { pixels[p] } else { [0; 5] });
        }
        Front::new(&mut block, width).fill(&mask, cancel)?;
        for (i, p) in patch.ids().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if labels[p] as usize == id && !known[p] {
                pixels[p] = block[i];
                known[p] = true;
                filled += 1;
            }
        }
    }
    Ok(filled)
}
