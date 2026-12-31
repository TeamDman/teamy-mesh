//! `Kandinsky3D` stages, independent of TRELLIS.2.
//! Specifications and qualification receipts live in docs/kandinsky3d.md.
mod artifact;
pub mod bake;
mod observation;
mod tensor_info;
mod texture_phase;
pub mod views;
pub use observation::Observation;
pub use tensor_info::TensorInfo;
pub use texture_phase::TexturePhase;
mod component;
mod inventory;
pub use artifact::Artifact;
pub use component::Component;
pub use inventory::Inventory;
mod capacity;
#[cfg(any(test, feature = "native-encoder"))]
mod capacity_error;
pub use capacity::Capacity;
#[cfg(any(test, feature = "native-encoder"))]
pub(crate) use capacity_error::CapacityError;
mod canvas;
mod conditioning;
mod conditioning_report;
mod input_report;
mod inputs;
mod resampler;
pub use canvas::Canvas;
pub use conditioning::Conditioning;
pub use conditioning_report::ConditioningReport;
pub use input_report::InputReport;
pub use inputs::Inputs;
mod flow;
mod lattice;
mod sampling_tree;
pub use sampling_tree::farthest_indices;
#[cfg(test)]
mod tests;
pub use flow::Flow;
pub use lattice::coarse_positions;
