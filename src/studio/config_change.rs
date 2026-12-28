use crate::sdk::Client;
use crate::sdk::Variant;
use eyre::Result;
use facet::Facet;
use std::path::PathBuf;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

/// One atomic setup action. An empty machine resets just the connection selection.
#[derive(Clone, Debug, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum ConfigChange {
    Weights(PathBuf),
    Dino(PathBuf),
    Machine(String),
    Reset,
    Validate,
}
impl ConfigChange {
    pub(super) fn apply(
        self,
        client: &Client,
        variant: Variant,
        cancel: &CancellationScope,
    ) -> Result<String> {
        let mut config = if matches!(self, Self::Reset) {
            client.configure(None, cancel)?
        } else {
            client.configuration()?
        };
        match self {
            Self::Weights(path) => config.weights = absolute(path)?,
            Self::Dino(path) => config.dino = absolute(path)?,
            Self::Machine(name) => config.machine = (!name.is_empty()).then_some(name),
            Self::Validate => {
                config.validate(variant)?;
                return Ok(format!(
                    "{} file sizes match the pinned workflow",
                    variant.name()
                ));
            }
            Self::Reset => return Ok("Using discovered paths".into()),
        }
        client.configure(Some(&config), cancel)?;
        Ok("Local worker configuration saved".into())
    }
}
