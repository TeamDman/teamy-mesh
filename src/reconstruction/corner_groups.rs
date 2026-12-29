use super::fan::next;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

/// Union-find of face corners. Two corners can be joined only if they
/// refer to the same source vertex. The smallest corner defines the ID.
#[derive(Clone)]
pub(super) struct CornerGroups(Vec<u32>);

impl CornerGroups {
    pub(super) fn new(size: usize) -> Result<Self> {
        Ok(Self((0..u32::try_from(size)?).collect()))
    }

    pub(super) fn root(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            let next = self.0[self.0[i as usize] as usize];
            self.0[i as usize] = next;
            i = next;
        }
        i
    }

    pub(super) fn join(&mut self, a: u32, b: u32) {
        let a = self.root(a);
        let b = self.root(b);
        self.0[a.max(b) as usize] = a.min(b);
    }

    pub(super) fn link(&mut self, [first, second]: [u32; 2]) {
        self.join(first, next(second));
        self.join(next(first), second);
    }

    pub(super) fn remap(mut self, mesh: &mut Surface, cancel: &CancellationScope) -> Result<()> {
        let mut points = Vec::with_capacity(mesh.points.len());
        let mut corner = 0_usize;
        for (i, face) in mesh.faces.iter_mut().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for index in face {
                // A parent is always earlier. Its new ID is available
                // already, even if the parent was not a root.
                let parent = self.0[corner] as usize;
                let id = if parent == corner {
                    ensure!(
                        points.len() < 4_000_000,
                        "Separated surface exceeds 4M vertices"
                    );
                    let id = u32::try_from(points.len())?;
                    points.push(mesh.points[*index as usize]);
                    id
                } else {
                    self.0[parent]
                };
                self.0[corner] = id;
                *index = id;
                corner += 1;
            }
        }
        mesh.points = points;
        Ok(())
    }
}
