use std::path::Path;

/// A decoded detail checkpoint and a fresh destination.
#[derive(Debug)]
pub struct FinishRequest<'a> {
    pub surface: &'a Path,
    pub output: &'a Path,
    pub triangles: u32,
    /// Hash intermediate reduction states. This adds readbacks and is off during generation.
    pub trace: bool,
    /// Optional pre-cleanup mesh snapshot after an accepted simplification round.
    pub capture_round: Option<u32>,
}
