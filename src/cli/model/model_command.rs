use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum ModelCommand {
    /// Evaluate a guarded BF16 texture stage with the native worker.
    KandinskyTexture(super::kandinsky_texture::ModelKandinskyTextureArgs),
    /// Render six texture views and align a cutout using native Rust.
    KandinskyRender(super::kandinsky_render::ModelKandinskyRenderArgs),
    /// Project the six-view color and material sheets into a textured GLB.
    KandinskyBake(super::kandinsky_bake::ModelKandinskyBakeArgs),
    /// Build a native, seam-indexed 2,048 px atlas for the texture stage.
    KandinskyUnwrap(super::kandinsky_unwrap::ModelKandinskyUnwrapArgs),
    /// Convert a coarse surface into 32,768 ordered detail anchors.
    KandinskyAnchors(super::kandinsky_anchors::ModelKandinskyAnchorsArgs),
    /// Reduce a decoded detail surface and export indexed geometry.
    KandinskyFinish(super::kandinsky_finish::ModelKandinskyFinishArgs),
    /// Decode verified latents through a native `Kandinsky3D` occupancy network.
    KandinskyDecode(super::kandinsky_decode::ModelKandinskyDecodeArgs),
    /// Run a native FP16 geometry flow with resumable checkpoints.
    KandinskySample(super::kandinsky_sample::ModelKandinskySampleArgs),
    /// Compute both `Kandinsky3D` image conditions with the native ViT-H+ worker.
    KandinskyEncode(super::kandinsky_encode::ModelKandinskyEncodeArgs),
    /// Sample game activity, GPU memory and pending reservations for one component.
    KandinskyCapacity(super::kandinsky_capacity::ModelKandinskyCapacityArgs),
    /// List model families, stable IDs and supported operations.
    Profiles(super::profiles::ModelProfilesArgs),
    /// Prepare the native `Kandinsky3D` geometry inputs and optional canvas preview.
    KandinskyPrepare(super::kandinsky_prepare::ModelKandinskyPrepareArgs),
    /// Inspect or fully verify the pinned `Kandinsky3D` encoder, geometry and texture.
    KandinskyCheck(super::kandinsky_check::ModelKandinskyCheckArgs),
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
