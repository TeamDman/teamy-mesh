//! Cell-aware diagnosis of the isolated decoder oracle and native outputs.
//! A missing child must never offset the remaining rows in a comparison.
mod cells;
pub(super) mod comparison;
pub use comparison::Comparison;
mod decode_comparison;
mod faces;
mod latent_match;
pub use latent_match::LatentMatch;
mod packet;
mod packet_entry;
mod packet_header;
mod sample_error;
mod saved_pair;
pub use decode_comparison::DecodeComparison;
pub use sample_error::SampleError;
