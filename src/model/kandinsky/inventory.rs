use super::Artifact;
use super::Component;
use crate::sdk::Configuration;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::Path;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

/// Local size inventory is separate from full content verification.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct Inventory {
    pub component: Component,
    pub files: usize,
    pub expected_files: usize,
    pub bytes: u64,
    pub expected_bytes: u64,
    pub issues: Vec<String>,
    pub verified: bool,
}
impl Inventory {
    /// # Errors
    /// Returns configuration or manifest errors. Missing assets are reported by name.
    pub fn discover(config: &Configuration) -> Result<Vec<Self>> {
        let manifest = Artifact::pinned()?;
        let root = config.kandinsky_path()?;
        Ok(Component::ALL
            .into_iter()
            .map(|group| Self::read(&root, &manifest, group))
            .collect())
    }
    /// Use a single readiness check for the desktop, CLI and job admission.
    /// Checksum verification at load time is still mandatory.
    pub(crate) fn required(items: &[Self], textured: bool) -> Result<()> {
        for component in Component::ALL {
            if component == Component::Texture && !textured {
                continue;
            }
            let title = component.title();
            let item = items
                .iter()
                .find(|item| item.component == component)
                .ok_or_else(|| eyre::eyre!("{title} inventory missing"))?;
            if let Some(issue) = item.issues.first() {
                eyre::bail!("{title} is unavailable. {issue}");
            }
            ensure!(
                item.expected_files != 0
                    && item.files == item.expected_files
                    && item.bytes == item.expected_bytes,
                "{title} inventory incomplete"
            );
        }
        Ok(())
    }

    fn read(root: &Path, manifest: &[Artifact], component: Component) -> Self {
        let mut inventory = Self {
            component,
            files: 0,
            expected_files: 0,
            bytes: 0,
            expected_bytes: 0,
            issues: vec![],
            verified: false,
        };
        for file in manifest.iter().filter(|f| f.group == component) {
            inventory.expected_bytes += file.size;
            inventory.expected_files += 1;
            let path = root.join(component.name()).join(&file.name);
            match path.metadata() {
                Ok(info) if info.is_file() && info.len() == file.size => {
                    inventory.bytes += file.size;
                    inventory.files += 1;
                }
                Ok(_) => inventory
                    .issues
                    .push(format!("Wrong size or type for {}", file.name)),
                Err(e) => inventory.issues.push(format!("{} ({e})", file.name)),
            }
        }
        inventory
    }

    /// # Errors
    /// Stop at the first absent, mismatched or cancelled file. A successful
    /// verification only describes this read, never a future load.
    pub fn verify(
        config: &Configuration,
        component: Option<Component>,
        mut notify: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Vec<Self>> {
        cancel.bail_if_cancelled()?;
        let manifest = Artifact::pinned()?;
        let root = config.kandinsky_path()?;
        let mut inventories = Self::discover(config)?;
        inventories.retain(|v| component.is_none_or(|c| c == v.component));
        for inv in &inventories {
            if let Some(issue) = inv.issues.first() {
                eyre::bail!("{}: {issue}", inv.component.title());
            }
        }
        let mut progress = Progress {
            bytes_total: Some(inventories.iter().map(|i| i.expected_bytes).sum()),
            items_total: Some(inventories.iter().map(|i| i.expected_files as u64).sum()),
            eta_basis: EtaBasis::Bytes,
            ..Progress::default()
        };
        let start = Instant::now();
        for inv in &mut inventories {
            ensure!(inv.expected_files != 0, "Empty artifact list");
            for file in manifest.iter().filter(|f| f.group == inv.component) {
                let path = root.join(inv.component.name()).join(&file.name);
                progress.phase = format!("Verifying {}/{}", file.group.name(), file.name);
                file.verify(&path, &mut progress, start, &mut notify, cancel)?;
            }
            inv.verified = true;
        }
        cancel.bail_if_cancelled()?;
        Ok(inventories)
    }
}

#[cfg(test)]
mod tests {
    use super::Component;
    use super::Inventory;

    #[test]
    fn geometry_requires_only_encoder_and_shape() -> eyre::Result<()> {
        let mut found = Component::ALL.map(|component| Inventory {
            component,
            files: 1,
            expected_files: 1,
            bytes: 64,
            expected_bytes: 64,
            issues: vec![],
            verified: false,
        });
        Inventory::required(&found, true)?;
        Inventory::required(&found[..2], false)?;
        assert!(Inventory::required(&found[..2], true).is_err());
        assert!(Inventory::required(&found[1..], false).is_err());
        found[2].issues.push("Texture file missing".into());
        Inventory::required(&found, false)?;
        assert!(Inventory::required(&found, true).is_err());
        found[1].files = 0;
        assert!(Inventory::required(&found, false).is_err());
        Ok(())
    }
}
