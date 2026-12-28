use crate::sdk::Settings;
use facet::Facet;
#[derive(Facet, Debug)]
pub(super) struct Request {
    pub settings: Settings,
    pub length: usize,
    pub trace_caddy: bool,
    pub operators: bool,
}
