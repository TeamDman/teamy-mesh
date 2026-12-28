use crate::model::DecodeTarget;
use crate::model::Precision;
use facet::Facet;
use std::path::PathBuf;

/// One sparse decoder invocation. The cascade starts at 32³, surface and texture at 64³.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct DecodeRequest {
    pub target: DecodeTarget,
    pub precision: Precision,
    pub occupancy: PathBuf,
    pub latent: PathBuf,
    pub guide: Option<PathBuf>,
    pub output: PathBuf,
}
