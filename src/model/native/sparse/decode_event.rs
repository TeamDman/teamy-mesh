use crate::sdk::Progress;

/// A completed decoder operation or an independent, uniformly tiled grid.
pub(super) enum DecodeEvent<'a> {
    Operation(&'a str, Option<usize>),
    Cells(&'a Progress),
}
