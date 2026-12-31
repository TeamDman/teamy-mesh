use crate::model::kandinsky::Inventory;
use crate::reference::game_check;
use crate::sdk::Configuration;
use crate::sdk::ModelProfile;
use crate::sdk::Settings;
use crate::sdk::Variant;
use crate::sdk::native_command;
use facet::Facet;
use std::env;
use std::path::Path;
use std::path::PathBuf;

/// Local path and length checks for the selected variant. This never launches a model or VM.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct Setup {
    pub config: Configuration,
    /// Actual profile directory for retained sources, revisions and checkpoints.
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub jobs_path: Option<PathBuf>,
    pub variant: Variant,
    #[facet(default)]
    pub inventory: Vec<Inventory>,
    pub weight_issue: Option<String>,
    #[facet(default)]
    pub alternative: Option<Variant>,
    pub gpu_issue: Option<String>,
    #[facet(default)]
    pub native_issue: Option<String>,
}
impl Setup {
    pub(crate) fn read(home: &Path, config: Configuration, settings: Settings) -> Self {
        let variant = settings.variant;
        let native_issue = env::current_exe()
            .map_err(eyre::Report::from)
            .and_then(|path| native_command(&path))
            .err()
            .map(|error| format!("{error:#}"));
        let gpu_issue = game_check().err().map(|error| format!("{error:#}"));
        if settings.profile == ModelProfile::Kandinsky3d {
            let (inventory, weight_issue) = match Inventory::discover(&config) {
                Ok(files) => (files, None),
                Err(e) => (vec![], Some(e.to_string())),
            };
            return Self {
                config,
                jobs_path: Some(home.join("jobs")),
                variant,
                inventory,
                weight_issue,
                alternative: None,
                gpu_issue,
                native_issue,
            };
        }
        let weight_issue = config.validate(variant).err().map(|e| format!("{e:#}"));
        let other = if variant == Variant::Turbo {
            Variant::Stock
        } else {
            Variant::Turbo
        };
        let alternative =
            (weight_issue.is_some() && config.validate(other).is_ok()).then_some(other);
        Self {
            config,
            jobs_path: Some(home.join("jobs")),
            alternative,
            inventory: vec![],
            variant,
            weight_issue,
            native_issue,
            gpu_issue,
        }
    }
}
