/// The shell takes priority even for tetrahedra on the outer hull.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CellRegion {
    Shell,
    Hull,
    Free,
}

impl CellRegion {
    pub(super) fn new(shell: bool, hull: bool) -> Self {
        if shell {
            Self::Shell
        } else if hull {
            Self::Hull
        } else {
            Self::Free
        }
    }
}
