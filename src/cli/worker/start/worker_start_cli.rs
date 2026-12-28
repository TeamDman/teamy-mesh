use crate::cli::output::CliOutput;
use crate::sdk::Backend;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::env;
use teamy_cancellation::CancellationScope;

/// Start a background Mesh worker. Weights load on the first generation request.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct WorkerStartArgs {
    /// Choose reference (isolated GPU, default), native-cpu (Rust), native-cuda (Turbo sampling and sparse decoding), native-cuda-full (all nine Turbo neural passes) or inspect for GLB audit.
    #[facet(args::named)]
    pub backend: Option<Backend>,
    /// Number of admitted jobs including the active request. Default 4.
    #[facet(args::named)]
    pub capacity: Option<usize>,
    /// Release the model after this many idle seconds. Default 90, zero keeps it loaded.
    #[facet(args::named)]
    pub idle_seconds: Option<u64>,
}
impl WorkerStartArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        Ok(CliOutput::facet(client.start(
            &env::current_exe()?,
            self.backend.unwrap_or_default(),
            self.capacity.unwrap_or(4),
            self.idle_seconds.unwrap_or(90),
            cancel,
        )?))
    }
}
