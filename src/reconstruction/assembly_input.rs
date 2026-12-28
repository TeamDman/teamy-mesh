#[cfg(feature = "native-encoder")]
use super::source::Source;
use std::path::PathBuf;
#[cfg(feature = "native-encoder")]
use teamy_cancellation::CancellationScope;

#[cfg(feature = "native-encoder")]
impl AssemblyInput {
    pub(crate) fn still_valid(&self, cancel: &CancellationScope) -> bool {
        Source::read(self, cancel).is_ok()
    }
}

/// Both decoder receipts must describe the same sparse volume and subdivision guide.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssemblyInput {
    Decoded {
        surface: PathBuf,
        appearance: PathBuf,
    },
    /// Project onto the source mesh and trilinearly sample the original voxel grid.
    Volume {
        surface: PathBuf,
        appearance: PathBuf,
        occupancy: PathBuf,
    },
    Glb(PathBuf),
}
