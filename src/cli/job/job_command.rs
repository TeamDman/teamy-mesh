use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Debug, Facet, Arbitrary, PartialEq)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum JobCommand {
    /// Submit one selected image or GLB to an explicitly running worker.
    Submit(super::submit::JobSubmitArgs),
    /// List revisions and their job states, newest first.
    List(super::list::JobListArgs),
    /// Read the durable job snapshot without starting a service.
    Status(super::status::JobStatusArgs),
    /// Read measured byte and item counters, stage, elapsed time, rates and ETA.
    Progress(super::progress::JobProgressArgs),
    /// Request cancellation of just this job. Check status for acknowledgement.
    Cancel(super::cancel::JobCancelArgs),
    /// Resolve a finished job to its provider handle, audit and output.
    Result(super::result::JobResultArgs),
    /// Write an audited copy or PNG map to a new file.
    Export(super::export::JobExportArgs),
    /// Create a distinct revision from the original staged source and settings.
    Retry(super::retry::JobRetryArgs),
    /// Add textures to a finished Kandinsky geometry job in a new revision.
    Texture(super::texture::JobTextureArgs),
}
