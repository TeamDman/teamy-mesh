use super::TokenReport;
use crate::model::WeightReport;
use facet::Facet;

/// Receipts for one resident model and one or both image sizes.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct Encoding {
    pub weights: WeightReport,
    pub sequences: Vec<TokenReport>,
}
