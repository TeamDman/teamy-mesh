use crate::sdk::Client;
use crate::sdk::ModelProfile;
use crate::sdk::Settings;
use crate::sdk::TextureCache;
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
    KandinskyRoot(PathBuf),
    TextureCache(TextureCache),
    Machine(String),
    Reset,
    Validate,
}
impl ConfigChange {
    pub(super) fn apply(
        self,
        client: &Client,
        settings: Settings,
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
            Self::KandinskyRoot(path) => config.kandinsky_root = Some(absolute(path)?),
            Self::TextureCache(policy) => config.texture_cache = policy,
            Self::Machine(name) => config.machine = (!name.is_empty()).then_some(name),
            Self::Validate => {
                config.validate_generation(settings)?;
                return Ok(match settings.profile {
                    ModelProfile::Kandinsky3d if settings.kandinsky.textured() =>
                        "Encoder, geometry and texture file sizes match the pinned revisions".into(),
                    ModelProfile::Kandinsky3d =>
                        "Encoder and geometry file sizes match. Texture files are optional for geometry only.".into(),
                    ModelProfile::Trellis2 => format!(
                        "{} file sizes match the pinned workflow", settings.variant.name()
                    ),
                });
            }
            Self::Reset => return Ok("Using discovered paths".into()),
        }
        client.configure(Some(&config), cancel)?;
        Ok("Local worker configuration saved".into())
    }
}
