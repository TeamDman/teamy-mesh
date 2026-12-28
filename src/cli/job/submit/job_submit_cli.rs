use crate::cli::output::CliOutput;
use crate::cli::settings_args::SettingsArgs;
use crate::sdk::Client;
use crate::sdk::Request;
use crate::sdk::Settings;
use crate::sdk::Task;
use crate::sdk::Variant;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Submit one selected image or GLB to an explicitly running worker.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct JobSubmitArgs {
    /// generate-mesh (default) or inspect-mesh.
    #[facet(args::named)]
    pub capability: Option<Task>,
    /// Transparent single-frame PNG, 2 to 4096 pixels per side.
    #[facet(args::named)]
    pub image: Option<String>,
    /// Selected image or GLB for provider v1. Use one of file, image or glb.
    #[facet(args::named)]
    pub file: Option<String>,
    /// Audit this textured GLB using a native CPU job.
    #[facet(args::named)]
    pub glb: Option<String>,
    /// Optional output parent folder. Each job writes a unique child.
    #[facet(args::named)]
    pub output: Option<String>,
    /// Explicit model ID trellis-2-turbo, trellis-2-stock or native-glb.
    #[facet(args::named)]
    pub model: Option<String>,
    /// Model and export settings.
    #[facet(flatten, default)]
    pub settings: SettingsArgs,
}
impl JobSubmitArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let client = Client::local()?;
        let task = self.capability.unwrap_or(if self.glb.is_some() {
            Task::InspectMesh
        } else {
            Task::GenerateMesh
        });
        let ((Some(selected), None, None, Task::GenerateMesh)
        | (None, Some(selected), None, _)
        | (None, None, Some(selected), Task::InspectMesh)) =
            (self.image, self.file, self.glb, task)
        else {
            eyre::bail!("Choose exactly one compatible --image, --glb or --file input");
        };
        let defaults = if task == Task::GenerateMesh {
            Settings::default().for_backend(client.worker_status()?.backend)
        } else {
            Settings::default()
        };
        let mut settings = self.settings.update(defaults)?;
        if task == Task::InspectMesh {
            eyre::ensure!(
                self.model
                    .as_deref()
                    .is_none_or(|name| name == task.model(&settings)),
                "Inspection uses --model native-glb"
            );
        } else if let Some(model) = self.model {
            let variant = match model.as_str() {
                "trellis-2-turbo" => Variant::Turbo,
                "trellis-2-stock" => Variant::Stock,
                _ => {
                    eyre::bail!("Unknown Mesh model {model}");
                }
            };
            eyre::ensure!(
                self.settings.variant.is_none_or(|v| v == variant),
                "Model and operation disagree"
            );
            settings.variant = variant;
        }
        eyre::ensure!(
            task != Task::InspectMesh || self.settings == SettingsArgs::default(),
            "Generation settings do not apply to inspection"
        );
        let request = Request {
            capability: task,
            input: selected.into(),
            output: self.output.map(Into::into),
            settings,
        };
        Ok(CliOutput::facet(client.submit(request, cancel)?))
    }
}
