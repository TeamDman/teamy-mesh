use crate::cli::output::CliOutput;
use crate::sdk::Client;
use crate::window::Geometry;
use crate::window::Operation;
use crate::window::Request;
use crate::window::Windows;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Resize the selected viewport and optionally change headless scale.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct WindowResizeArgs {
    /// Explicit ID returned by window list.
    #[facet(args::named)]
    pub id: String,
    /// Optional revision check.
    #[facet(args::named)]
    pub revision: Option<u64>,
    /// Logical viewport width, default 1320.
    #[facet(args::named)]
    pub width: Option<u32>,
    /// Logical viewport height, default 840.
    #[facet(args::named)]
    pub height: Option<u32>,
    /// Headless pixels per logical point, default 1. Native windows follow display DPI.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub scale: Option<f32>,
}
impl WindowResizeArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        let windows = Windows::new(&client);
        let current = windows.snapshot(&self.id)?.geometry;
        let request = Request {
            window: self.id,
            revision: self.revision,
            operation: Operation::Resize(
                Geometry {
                    width: self.width.unwrap_or(current.width),
                    height: self.height.unwrap_or(current.height),
                    scale: self.scale.unwrap_or(current.scale),
                }
                .validate()?,
            ),
        };
        Ok(CliOutput::facet(windows.send(&request, None, cancel)?))
    }
}
