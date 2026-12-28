//! Cell-aware diagnosis of the isolated decoder oracle and native outputs.
//! A missing child must never offset the remaining rows in a comparison.
mod cells;
mod decode_comparison;
mod faces;
mod packet;
mod packet_entry;
mod packet_header;
mod sample_error;
pub use decode_comparison::DecodeComparison;
pub use sample_error::SampleError;
