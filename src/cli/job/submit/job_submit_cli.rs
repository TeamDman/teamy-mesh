use crate::cli::output::CliOutput;
use crate::cli::settings_args::SettingsArgs;
use crate::sdk::Client;
use crate::sdk::ModelProfile;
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
    /// Reject a changed file before enqueueing. Use the SHA-256 from input preparation.
    #[facet(args::named)]
    pub expect_sha256: Option<String>,
    /// Optional output parent folder. Each job writes a unique child.
    #[facet(args::named)]
    pub output: Option<String>,
    /// Explicit model ID trellis-2-turbo, trellis-2-stock, kandinsky3d or native-glb.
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
        let mut args = self.settings;
        if task == Task::GenerateMesh
            && let Some(model) = self.model.as_deref()
        {
            let (profile, variant) = match model {
                "trellis-2-turbo" => (ModelProfile::Trellis2, Some(Variant::Turbo)),
                "trellis-2-stock" => (ModelProfile::Trellis2, Some(Variant::Stock)),
                "kandinsky3d" => (ModelProfile::Kandinsky3d, None),
                _ => {
                    eyre::bail!("Unknown Mesh model {model}");
                }
            };
            eyre::ensure!(
                args.profile.is_none_or(|v| v == profile)
                    && args.variant.is_none_or(|v| Some(v) == variant),
                "Model and operation disagree"
            );
            args.profile = Some(profile);
            args.variant = variant;
        }
        let settings = args.update(defaults)?;
        if task == Task::InspectMesh {
            eyre::ensure!(
                self.model
                    .as_deref()
                    .is_none_or(|name| name == task.model(&settings)),
                "Inspection uses --model native-glb"
            );
        }
        eyre::ensure!(
            task != Task::InspectMesh || args == SettingsArgs::default(),
            "Generation settings do not apply to inspection"
        );
        let request = Request {
            capability: task,
            input: selected.into(),
            output: self.output.map(Into::into),
            settings,
        };
        let job = if let Some(expected) = self.expect_sha256 {
            client.submit_verified(request, &expected, cancel)?
        } else {
            client.submit(request, cancel)?
        };
        Ok(CliOutput::facet(job))
    }
}
