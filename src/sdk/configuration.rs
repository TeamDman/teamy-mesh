use super::Client;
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
        })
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
            self.weights.is_absolute() && self.dino.is_absolute(),
            "Worker paths must be absolute"
        );
        Ok(())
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
