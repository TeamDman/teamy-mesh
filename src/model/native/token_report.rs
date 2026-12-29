use super::Comparison;
use crate::conditioning::Preparation;
use crate::model::Attention;
use crate::model::DinoEvaluation;
use crate::model::DinoStorage;
use crate::sdk::Progress;
use facet::Facet;
use std::path::PathBuf;

/// The sequence includes the class and four register tokens before the patch grid.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct TokenReport {
    pub preparation: Preparation,
    pub attention: Attention,
    pub storage: DinoStorage,
    #[facet(default,skip_serializing_if = Option::is_none)]
    pub evaluation: Option<DinoEvaluation>,
    pub shape: [u32; 3],
    pub bytes: u64,
    pub sha256: String,
    pub mean: f64,
    pub root_mean_square: f64,
    pub progress: Progress,
    pub output: Option<PathBuf>,
    pub comparison: Option<Comparison>,
}
