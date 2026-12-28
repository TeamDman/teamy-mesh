use crate::reference::game_check;
use crate::sdk::Configuration;
use crate::sdk::Variant;
use crate::sdk::native_command;
use facet::Facet;
use std::env;

/// Local path and length checks for the selected variant. This never launches a model or VM.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct Setup {
    pub config: Configuration,
    pub variant: Variant,
    pub weight_issue: Option<String>,
    #[facet(default)]
    pub alternative: Option<Variant>,
    pub gpu_issue: Option<String>,
    #[facet(default)]
    pub native_issue: Option<String>,
}
impl Setup {
    pub(crate) fn read(config: Configuration, variant: Variant) -> Self {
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
            alternative,
            variant,
            weight_issue,
            native_issue: env::current_exe()
                .map_err(eyre::Report::from)
                .and_then(|path| native_command(&path))
                .err()
                .map(|error| format!("{error:#}")),
            gpu_issue: game_check().err().map(|error| format!("{error:#}")),
        }
    }
}
