use crate::asset::ExportPart;
use crate::cli::output::CliOutput;
use crate::sdk::Client;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Write an audited copy or PNG map to a new file.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct JobExportArgs {
    /// Opaque ID returned by job submit.
    #[facet(args::named)]
    pub id: String,
    /// Destination file.
    #[facet(args::named)]
    pub output: String,
    /// Select model (default), indexed, base-color or metallic-roughness.
    /// Indexed only merges byte-identical native corners. It preserves UV seams.
    #[facet(args::named)]
    pub part: Option<ExportPart>,
}
impl JobExportArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        Ok(CliOutput::facet(client.export(
            &self.id.parse()?,
            Path::new(&self.output),
            self.part.unwrap_or_default(),
            cancel,
        )?))
    }
}
