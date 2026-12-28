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
    /// Compare a native decoder pair with a verified CPU reference packet, matching cells by path.
    Compare(super::compare::ModelCompareArgs),
    /// Decode a sparse shape or texture pass on CPU.
    Decode(super::decode::ModelDecodeArgs),
    /// Run the optional native `DINOv3` encoder on CPU.
    Encode(super::encode::ModelEncodeArgs),
    /// Set this profile's temporary pending GPU budget without loading a model.
    Reserve(super::reserve::ModelReserveArgs),
    /// Run a resumable native flow on CPU, or use --cuda for an explicit Turbo f32 GPU pass.
    Sample(super::sample::ModelSampleArgs),
    /// Show the exact four Euler schedules without loading weights.
    Schedule(super::schedule::ModelScheduleArgs),
    /// Decode a structure latent with the native shape VAE on CPU.
    Structure(super::structure::ModelStructureArgs),
    /// Read one typed safetensors index, optionally verifying all weights.
    Inspect(super::inspect::ModelInspectArgs),
}
