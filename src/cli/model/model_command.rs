use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum ModelCommand {
    /// Inspect live GPU admission without loading models or starting a container.
    Admission(super::admission::ModelAdmissionArgs),
    /// Reconstruct a textured GLB from matching native decodes or another GLB.
    Assemble(super::assemble::ModelAssembleArgs),
    /// Project materials onto an existing static GLB while preserving indexed geometry and UVs.
    Bake(super::bake::ModelBakeArgs),
    /// Compare sparse outputs with a CPU fixture, CUDA capture or native peer.
    Compare(super::compare::ModelCompareArgs),
    /// Verify exact layout and compare embedded material bytes in two GLBs.
    CompareBake(super::compare_bake::ModelCompareBakeArgs),
    /// Measure dual extraction, sheet splitting, smoothing and reduction from a caddy recording.
    CompareContour(super::compare_contour::ModelCompareContourArgs),
    /// Audit the native caddy steps against an isolated CPU trajectory.
    CompareFlow(super::compare_flow::ModelCompareFlowArgs),
    /// Align native caddy tensors and the synthetic isolated reference by cell.
    CompareTrace(super::compare_trace::ModelCompareTraceArgs),
    /// Serve a single active job over the native worker’s private CUDA channel.
    CudaSession(super::cuda_session::ModelCudaSessionArgs),
    /// Decode a sparse shape or texture pass on CPU or explicitly on CUDA.
    Decode(super::decode::ModelDecodeArgs),
    /// Encode with native `DINOv3` on CPU or explicitly on CUDA.
    Encode(super::encode::ModelEncodeArgs),
    /// Set this profile's temporary pending GPU budget without loading a model.
    Reserve(super::reserve::ModelReserveArgs),
    /// Run a resumable native flow on CPU, or use --cuda for an explicit Turbo GPU pass.
    Sample(super::sample::ModelSampleArgs),
    /// Show the exact four Euler schedules without loading weights.
    Schedule(super::schedule::ModelScheduleArgs),
    /// Decode a structure latent with the native shape VAE on CPU or CUDA.
    Structure(super::structure::ModelStructureArgs),
    /// Read one typed safetensors index, optionally verifying all weights.
    Inspect(super::inspect::ModelInspectArgs),
    /// Trace only the synthetic tea caddy on the isolated Turbo Hybrid GPU reference.
    Trace(super::trace::ModelTraceArgs),
}
