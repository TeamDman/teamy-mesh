use super::Geometry;
use crate::studio::Resource;
use std::path::PathBuf;

/// A single studio viewport. Detached windows can start from an independent session.
#[derive(Clone, Debug, Default)]
pub struct Launch {
    pub headless: bool,
    pub isolated: bool,
    pub geometry: Geometry,
    pub resource: Resource,
    pub output: Option<PathBuf>,
    pub demo: bool,
}
