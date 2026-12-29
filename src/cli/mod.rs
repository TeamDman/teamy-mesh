use tokio::runtime::Builder;
pub mod cache;
mod camera_args;
pub mod capabilities;
pub mod config;
pub mod cutout;
pub mod export;
pub mod facet_shape;
pub mod global_args;
pub mod gui;
pub mod home;
pub mod inspect;
pub mod job;
mod launch_args;
pub mod model;
pub mod output;
pub mod prepare;
pub mod preview;
mod settings_args;
pub mod studio;
mod target_args;
pub mod window;
pub mod worker;

use crate::cli::cache::CacheArgs;
use crate::cli::global_args::GlobalArgs;
use crate::cli::home::HomeArgs;
use crate::cli::inspect::InspectArgs;
use crate::cli::output::CliOutput;
use arbitrary::Arbitrary;
use eyre::Context;
use facet::Facet;
use figue::FigueBuiltins;
use figue::{self as args};
use teamy_cancellation::CancellationScope;

/// Generate, inspect and preview local textured 3D assets.
///
///
/// Environment variables:
/// - `TEAMY_MESH_HOME` overrides the resolved application home directory.
/// - `TEAMY_MESH_CACHE` overrides the resolved cache directory.
/// - `TEAMY_MESH_GPU_COORDINATOR_DIR` adds another local GPU reservation directory.
/// - `RUST_LOG` provides a tracing filter when `--log-filter` is omitted.
#[derive(Facet, Arbitrary, Debug)]
pub struct Cli {
    /// Global arguments (`debug`, `log_filter`, `log_file`).
    #[facet(flatten)]
    pub global_args: GlobalArgs,

    /// Standard CLI options (help, version, completions).
    #[facet(flatten)]
    #[arbitrary(default)]
    pub builtins: FigueBuiltins,

    /// The command to run.
    #[facet(args::subcommand)]
    pub command: Command,
}

impl Cli {
    /// # Errors
    ///
    /// This function will return an error if the tokio runtime cannot be built or if the command fails.
    pub fn invoke(self, cancellation: &CancellationScope) -> eyre::Result<CliOutput> {
        let runtime = Builder::new_current_thread()
            .enable_all()
            .build()
            .wrap_err("Failed to build tokio runtime")?;
        runtime.block_on(
            cancellation.cancellable_scope(|cancellation| async move {
                self.command.invoke(&cancellation)
            }),
        )
    }
}

/// Generate, inspect and preview local textured 3D assets.
///
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[repr(u8)]
pub enum Command {
    /// Open Teamy Mesh in an interactive desktop window.
    Gui(gui::GuiArgs),
    /// List, show, resize and capture live windows.
    Window(window::WindowArgs),
    /// Navigate and edit saved or live resource tabs.
    Studio(studio::StudioArgs),
    /// Show provider readiness without starting a worker.
    Capabilities(capabilities::CapabilitiesArgs),
    /// Start, stop or inspect the Mesh worker.
    Worker(worker::WorkerArgs),
    /// Manage local cache and Podman machine selection.
    Config(config::ConfigArgs),
    /// Inspect weights and run native inference stages.
    Model(model::ModelArgs),
    /// Submit, monitor, cancel and export revisions.
    Job(job::JobArgs),
    /// Cache-related commands.
    Cache(CacheArgs),
    /// Home-related commands.
    Home(HomeArgs),
    /// Inspect a textured GLB and audit its topology.
    Inspect(InspectArgs),
    /// Remove an edge-connected solid background from a PNG.
    Cutout(cutout::CutoutArgs),
    /// Crop and composite the image for a conditioning pass in native Rust.
    Prepare(prepare::PrepareArgs),
    /// Render a GLB or intermediate occupancy grid as a PNG on CPU.
    Preview(preview::PreviewArgs),
    /// Export an audited copy or extract a PNG atlas.
    Export(export::ExportArgs),
}

impl Command {
    /// # Errors
    ///
    /// This function will return an error if the subcommand fails.
    pub fn invoke(self, cancellation: &CancellationScope) -> eyre::Result<CliOutput> {
        match self {
            Command::Capabilities(args) => args.invoke(cancellation),
            Command::Worker(args) => args.invoke(cancellation),
            Command::Config(args) => args.invoke(cancellation),
            Command::Model(args) => args.invoke(cancellation),
            Command::Job(args) => args.invoke(cancellation),
            Command::Gui(args) => args.invoke(cancellation),
            Command::Window(args) => args.invoke(cancellation),
            Command::Studio(args) => args.invoke(cancellation),
            Command::Cache(args) => args.invoke(),
            Command::Home(args) => args.invoke(),
            Command::Cutout(args) => args.invoke(cancellation),
            Command::Prepare(args) => args.invoke(cancellation),
            Command::Inspect(args) => args.invoke(cancellation),
            Command::Preview(args) => args.invoke(cancellation),
            Command::Export(args) => args.invoke(cancellation),
        }
    }
}
