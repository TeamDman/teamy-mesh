//! Native `Kandinsky3D` inference. The oracle runs separately in Podman.
#[cfg(mesh_cuda_warp)]
mod anchor_grid;
#[cfg(mesh_cuda_warp)]
mod anchor_report;
#[cfg(mesh_cuda_warp)]
mod anchor_request;
#[cfg(mesh_cuda_warp)]
mod anchors;
#[cfg(mesh_cuda_warp)]
mod surface_input;
#[cfg(mesh_cuda_warp)]
pub use anchor_report::AnchorReport;
#[cfg(mesh_cuda_warp)]
pub use anchor_request::AnchorRequest;
#[cfg(mesh_cuda_warp)]
pub use anchors::anchors;
#[cfg(mesh_cuda_warp)]
mod block;
#[cfg(mesh_cuda_warp)]
mod di_t;
#[cfg(mesh_cuda_warp)]
mod flow_checkpoint;
#[cfg(mesh_cuda_warp)]
mod flow_inputs;
#[cfg(mesh_cuda_warp)]
mod flow_report;
#[cfg(mesh_cuda_warp)]
mod flow_request;
#[cfg(mesh_cuda_warp)]
mod raw_input;
#[cfg(mesh_cuda_warp)]
mod rotation;
#[cfg(mesh_cuda_warp)]
mod rows;
#[cfg(mesh_cuda_warp)]
mod sampling;
mod slab;
#[cfg(mesh_cuda_warp)]
pub use flow_checkpoint::FlowCheckpoint;
#[cfg(mesh_cuda_warp)]
pub use flow_report::FlowReport;
#[cfg(mesh_cuda_warp)]
pub use flow_request::FlowRequest;
#[cfg(mesh_cuda_warp)]
pub use sampling::sample;
#[cfg(mesh_cuda_warp)]
mod clean_mesh;
#[cfg(mesh_cuda_warp)]
mod cleanup_report;
#[cfg(mesh_cuda_warp)]
mod coarse_tree;
#[cfg(mesh_cuda_warp)]
mod completion;
#[cfg(mesh_cuda_warp)]
mod decoder;
#[cfg(mesh_cuda_warp)]
mod decoder_report;
#[cfg(mesh_cuda_warp)]
mod decoder_request;
#[cfg(mesh_cuda_warp)]
mod field;
#[cfg(mesh_cuda_warp)]
mod field_call;
#[cfg(mesh_cuda_warp)]
mod finish;
#[cfg(mesh_cuda_warp)]
mod finish_report;
#[cfg(mesh_cuda_warp)]
mod finish_request;
#[cfg(mesh_cuda_warp)]
pub use cleanup_report::CleanupReport;
#[cfg(mesh_cuda_warp)]
mod grid;
#[cfg(mesh_cuda_warp)]
mod hole_report;
#[cfg(mesh_cuda_warp)]
mod holes;
#[cfg(mesh_cuda_warp)]
pub use hole_report::HoleReport;
#[cfg(mesh_cuda_warp)]
mod incidence;
#[cfg(mesh_cuda_warp)]
mod lattice;
#[cfg(mesh_cuda_warp)]
mod marching;
#[cfg(mesh_cuda_warp)]
mod orientation;
#[cfg(mesh_cuda_warp)]
mod patch_boxes;
#[cfg(mesh_cuda_warp)]
mod reduce_call;
#[cfg(mesh_cuda_warp)]
mod reduction;
#[cfg(mesh_cuda_warp)]
mod reduction_digest;
#[cfg(mesh_cuda_warp)]
pub use reduction_digest::ReductionDigest;
#[cfg(mesh_cuda_warp)]
mod rings;
#[cfg(mesh_cuda_warp)]
pub use finish::finish;
#[cfg(mesh_cuda_warp)]
pub use finish_report::FinishReport;
#[cfg(mesh_cuda_warp)]
pub use finish_request::FinishRequest;
#[cfg(mesh_cuda_warp)]
mod repair_report;
#[cfg(mesh_cuda_warp)]
pub use repair_report::RepairReport;
#[cfg(mesh_cuda_warp)]
mod refinement;
#[cfg(mesh_cuda_warp)]
mod surface;
#[cfg(mesh_cuda_warp)]
mod surface_report;
#[cfg(mesh_cuda_warp)]
pub use surface_report::SurfaceReport;
#[cfg(mesh_cuda_warp)]
mod occupancy;
#[cfg(mesh_cuda_warp)]
mod order;
#[cfg(mesh_cuda_warp)]
mod sparse;
#[cfg(mesh_cuda_warp)]
mod voxel_conv;
#[cfg(mesh_cuda_warp)]
mod voxel_level;
#[cfg(mesh_cuda_warp)]
pub use decoder_report::DecoderReport;
#[cfg(mesh_cuda_warp)]
pub use decoder_request::DecoderRequest;
#[cfg(mesh_cuda_warp)]
pub use occupancy::decode;
mod dino;
mod encode_report;
mod encode_request;
mod parameters;
#[cfg(mesh_cuda_warp)]
mod texture;
mod trace;
pub use crate::model::kandinsky::Observation;
pub use crate::model::kandinsky::TensorInfo;
pub use dino::encode;
#[cfg(mesh_cuda_warp)]
pub(crate) use dino::encode_checked;
pub use encode_report::EncodeReport;
pub use encode_request::EncodeRequest;
#[cfg(mesh_cuda_warp)]
pub use texture::TextureReport;
#[cfg(mesh_cuda_warp)]
pub use texture::TextureRequest;
#[cfg(mesh_cuda_warp)]
pub use texture::texture;
