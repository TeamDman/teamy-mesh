//! Rust/LibTorch execution of the pinned models. CPU unless a guarded CUDA stage is explicitly selected.
#[cfg(mesh_cuda_warp)]
mod activation;
mod coarse_control;
mod cuda_child;
mod cuda_dense;
pub mod kandinsky;
mod page_plan;
#[cfg(any(test, mesh_cuda_warp))]
mod query_pages;
#[cfg(mesh_cuda_warp)]
mod stream;
mod stream_control;
#[cfg(mesh_cuda_warp)]
mod stream_trace;
pub(crate) use cuda_dense::DenseFiles;
mod cuda_mailbox;
mod cuda_pass;
mod cuda_stage;
mod device_session;
mod session_protocol;
mod session_runner;
mod session_scope;
mod session_weights;
#[cfg(mesh_cuda_warp)]
pub(crate) use cuda_pass::check_environment;
pub(crate) use cuda_pass::sample_cuda;
pub(crate) use session_protocol::SessionTask;
pub(crate) use session_runner::serve_session;
mod attention;
mod native_job;
mod pipeline;
mod recovery;
mod runtime;
use super::comparison::comparison;
pub(crate) use runtime::NativeRuntime;
pub(crate) use runtime::kandinsky_headroom;
mod decoded_mesh;
mod encoder;
mod euler;
mod gaussian;
pub(crate) use euler::noise_bytes;
mod flow;
mod flow_attention;
mod flow_block;
mod online_attention;
mod operator_probe;
#[cfg(mesh_cuda_warp)]
mod warp;
#[cfg(any(test, mesh_cuda_warp))]
mod warp_layout;
pub(crate) use operator_probe::AttentionStudy;
pub use operator_probe::AttentionTrial;
pub use operator_probe::OperatorMeasurement;
pub use operator_probe::OperatorReport;
pub use operator_probe::ProjectionTrial;
pub use operator_probe::WarpTrial;
mod sample_checkpoint;
mod sample_report;
mod sample_request;
mod sampling;
mod sparse;
pub use crate::model::DecodeReport;
pub use sparse::DecodeRequest;
pub use sparse::SparseDecoder;
mod spatial_rotation;
pub use crate::model::SampleCheckpoint;
pub use flow::Flow;
pub use sample_report::SampleReport;
pub use sample_request::SampleRequest;
pub use sampling::Sampling;
mod encoding;
mod features;
mod probe;
mod projection;
mod rope;
mod structure_decoder;
mod structure_latent;
mod structure_report;
mod structure_volume;
pub use structure_decoder::StructureDecoder;
pub use structure_latent::StructureLatent;
pub use structure_report::StructureReport;
pub use structure_volume::StructureVolume;
mod token_report;
mod weights;

pub use comparison::Comparison;
pub use encoder::Encoder;
pub use encoding::Encoding;
pub use features::Features;
pub use token_report::TokenReport;
use weights::Weights;

pub(crate) fn require_cpu() -> eyre::Result<()> {
    use std::env;
    eyre::ensure!(
        env::var("CUDA_VISIBLE_DEVICES").as_deref() == Ok("-1"),
        "Set CUDA_VISIBLE_DEVICES=-1 before using the CPU model. See scripts/Use-MeshTorch.ps1."
    );
    Ok(())
}
