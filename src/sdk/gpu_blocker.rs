use facet::Facet;
use std::fmt::Display;
use std::fmt::Formatter;
use std::fmt::Result;

/// Highest-priority evidence from the GPU inventory. Never contains process names.
/// A game takes precedence over an unreadable entry, then compute and WSL.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum GpuBlocker {
    Wsl,
    Compute,
    Unverified,
    Game,
}

impl Display for GpuBlocker {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        f.write_str(match self {
            Self::Wsl => "A WSL compute context is using GPU 0",
            Self::Compute => "Another compute task is using GPU 0",
            Self::Unverified => "Cannot verify a GPU process",
            Self::Game => "A game is using GPU 0",
        })
    }
}
