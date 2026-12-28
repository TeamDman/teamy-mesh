use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Debug, Facet, Arbitrary, PartialEq)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum WorkerCommand {
    /// Start a background Mesh worker. Weights load on the first generation request.
    Start(super::start::WorkerStartArgs),
    /// Run the Mesh worker in the foreground until stopped.
    Serve(super::serve::WorkerServeArgs),
    /// Read ownership, capacity, active job and loaded variant.
    Status(super::status::WorkerStatusArgs),
    /// Stop this profile’s worker and release its model. Wait for acknowledgement.
    Stop(super::stop::WorkerStopArgs),
}
