use super::Client;
use super::TextureCache;
use super::read_record;
use super::replace;
use crate::paths::APP_CACHE_ENV_VAR;
use crate::paths::CacheHome;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::env;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

/// Existing rootless WSL machine and locally authorized files. No downloads.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct Configuration {
    pub machine: Option<String>,
    pub weights: PathBuf,
    pub dino: PathBuf,
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub kandinsky_root: Option<PathBuf>,
    #[facet(default)]
    pub texture_cache: TextureCache,
}

impl Configuration {
    /// # Errors
    /// A missing current directory prevents relative development-cache discovery.
    pub fn discover() -> Result<Self> {
        let cwd = env::current_dir()?;
        let binary = env::current_exe()?;
        let mut roots = cwd
            .ancestors()
            .chain(binary.ancestors())
            .map(|dir| dir.join("teamy-docs").join(".scratch").join("trellis"));
        let root = if let Some(path) = env::var_os(APP_CACHE_ENV_VAR) {
            absolute(path)?
        } else if let Some(root) = roots.find(|p| p.join("weights").is_dir()) {
            root
        } else {
            CacheHome::resolve()?.0
        };
        Ok(Self {
            weights: root.join("weights"),
            dino: root.join("licensed-dino").join("model.safetensors"),
            machine: None,
            kandinsky_root: None,
            texture_cache: TextureCache::default(),
        })
    }
    /// # Errors
    /// Resolves an independent model cache. Never reuse a TRELLIS encoder.
    pub fn kandinsky_path(&self) -> Result<PathBuf> {
        if let Some(path) = &self.kandinsky_root {
            ensure!(path.is_absolute(), "Kandinsky cache root must be absolute");
            return Ok(path.clone());
        }
        Ok(CacheHome::resolve()?.0.join("kandinsky3d"))
    }

    pub(crate) fn selected(&self, role: &str) -> PathBuf {
        if role == "dino" {
            self.dino.clone()
        } else {
            self.weights.join(format!("{role}.safetensors"))
        }
    }
    pub(crate) fn check(&self) -> Result<()> {
        if let Some(machine) = &self.machine {
            ensure!(
                machine
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_alphanumeric)
                    && machine
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-')),
                "Invalid Podman machine name"
            );
        }
        ensure!(
            self.weights.is_absolute()
                && self.dino.is_absolute()
                && self
                    .kandinsky_root
                    .as_ref()
                    .is_none_or(|root| root.is_absolute()),
            "Worker paths must be absolute"
        );
        Ok(())
    }
    pub(crate) fn validate_generation(&self, settings: super::Settings) -> Result<()> {
        use super::ModelProfile;
        use crate::model::kandinsky::Inventory;
        if settings.profile == ModelProfile::Trellis2 {
            return self.validate(settings.variant);
        }
        self.check()?;
        Inventory::required(&Inventory::discover(self)?, settings.kandinsky.textured())
    }
    /// Check local lengths only. A worker verifies full digests before model load.
    ///
    /// # Errors
    /// Returns the missing or mismatched weight role.
    pub fn validate(&self, variant: super::Variant) -> Result<()> {
        use crate::json::Node;
        self.check()?;
        let manifest: facet_value::Value =
            facet_json::from_str(include_str!("../../reference/weights.json"))?;
        for role in ["shape", "texture", "dino", variant.name()] {
            let path = self.selected(role);
            let entry = path
                .metadata()
                .map_err(|e| eyre::eyre!("Cannot read {role} weights: {e}"))?;
            ensure!(
                entry.is_file()
                    && entry.len() == u64::try_from(manifest.field(role)?.index("size")?)?,
                "The {role} file length differs from the qualified revision"
            );
        }
        Ok(())
    }
    /// # Errors
    /// Returns local path resolution errors.
    pub fn with_paths(
        mut self,
        weights: Option<&Path>,
        dino: Option<&Path>,
        machine: Option<String>,
    ) -> Result<Self> {
        if let Some(path) = weights {
            self.weights = absolute(path)?;
        }
        if let Some(path) = dino {
            self.dino = absolute(path)?;
        }
        if machine.is_some() {
            self.machine = machine;
        }
        self.check()?;
        Ok(self)
    }
}

impl Client {
    /// # Errors
    /// Reports bad local configuration without silently substituting another source.
    pub fn configuration(&self) -> Result<Configuration> {
        let path = self.home.join("config.json");
        let value = if path.try_exists()? {
            read_record(&path)?
        } else {
            Configuration::discover()?
        };
        value.check()?;
        Ok(value)
    }
    /// # Errors
    /// Configuration cannot change while a worker owns a snapshot of it.
    pub fn configure(
        &self,
        config: Option<&Configuration>,
        cancel: &CancellationScope,
    ) -> Result<Configuration> {
        let _gate = self.gate(cancel)?;
        let _models = self.model_lease()?;
        ensure!(
            !self.worker_status()?.running,
            "Stop the Mesh worker before changing configuration"
        );
        let path = self.home.join("config.json");
        if let Some(config) = config {
            config.check()?;
            replace(&path, config)?;
        } else if path.try_exists()? {
            fs::remove_file(&path)?;
        }
        self.configuration()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_kandinsky_config_keeps_paths_and_memory_policy_round_trips() -> Result<()> {
        let data = r#"{"weights":"weights","dino":"authorized/model.safetensors","machine":null}"#;
        let mut config: Configuration = facet_json::from_str(data)?;
        assert_eq!(config.weights, Path::new("weights"));
        assert_eq!(config.dino, Path::new("authorized/model.safetensors"));
        assert_eq!(config.kandinsky_root, None);
        assert_eq!(config.texture_cache, TextureCache::Auto);
        config.kandinsky_root = Some(PathBuf::from("second-cache"));
        config.texture_cache = TextureCache::Stream;
        let encoded = facet_json::to_string(&config)?;
        let saved: Configuration = facet_json::from_str(&encoded)?;
        assert_eq!(config, saved);
        Ok(())
    }
}
