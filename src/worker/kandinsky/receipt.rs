use crate::sdk::JobId;
use facet::Facet;

#[derive(Debug, Facet)]
pub(super) struct Receipt {
    pub(super) attempt: JobId,
    pub(super) parent: String,
    pub(super) signature: String,
}
