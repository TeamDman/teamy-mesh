use super::Page;
use super::Resource;
use super::Studio;
use crate::asset::Asset;
use crate::file_io;
use crate::sdk::Client;
use crate::sdk::JobId;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use std::path::PathBuf;
use teamy_cancellation::CancellationScope;

/// A second asset, pinned by content. Each tab owns its own divider.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct Comparison {
    pub path: PathBuf,
    pub job: Option<JobId>,
    pub sha256: String,
    pub triangles: usize,
    pub split: u8,
}

impl Comparison {
    fn resolve(
        client: &Client,
        resource: Resource,
        split: u8,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let (path, expected) = if let Some(id) = &resource.job {
            let result = client.result(id)?;
            (client.retained_path(&result)?, Some(result.sha256))
        } else {
            (
                resource
                    .glb
                    .ok_or_else(|| eyre!("Choose a tab with a finished GLB"))?,
                None,
            )
        };
        let bytes = file_io::read(&path, cancel)?;
        let sha256 = file_io::digest(&bytes, cancel)?;
        ensure!(
            expected.is_none_or(|v| v == sha256),
            "The comparison revision failed its digest check"
        );
        let report = Asset::decode(&bytes, cancel)?.inspect(cancel)?;
        Ok(Self {
            path,
            job: resource.job,
            sha256,
            triangles: report.triangles,
            split,
        })
    }

    /// Open the exact asset originally selected. Replacing an external file
    /// requires an explicit reselection before it can be compared again.
    ///
    /// # Errors
    /// Rejects a stale revision, changed model, invalid GLB or cancellation.
    pub fn open(&self, client: &Client, cancel: &CancellationScope) -> Result<Asset> {
        if let Some(id) = &self.job {
            let result = client.result(id)?;
            ensure!(
                client.retained_path(&result)? == self.path && result.sha256 == self.sha256,
                "The comparison revision changed"
            );
        }
        let bytes = file_io::read(&self.path, cancel)?;
        ensure!(
            file_io::digest(&bytes, cancel)? == self.sha256,
            "Comparison file changed. Select the GLB again"
        );
        let asset = Asset::decode(&bytes, cancel)?;
        ensure!(
            asset.faces.len() == self.triangles,
            "Comparison triangle count changed"
        );
        Ok(asset)
    }

    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            self.split <= 100
                && self.triangles > 0
                && self.path.is_absolute()
                && self.sha256.len() == 64
                && self.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "Invalid saved comparison"
        );
        Ok(())
    }
}

/// Pick one target, adjust the current split, or clear the comparison.
#[derive(Clone, Debug, Default, Facet)]
pub struct Compare {
    pub glb: Option<PathBuf>,
    pub tab: Option<String>,
    pub job: Option<JobId>,
    pub split: Option<u8>,
    pub clear: bool,
}

impl Compare {
    pub(super) fn apply(
        self,
        studio: &mut Studio,
        client: &Client,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let target = match (self.glb, self.tab, self.job) {
            (Some(path), None, None) if !self.clear => Some(Resource::paths(None, Some(path))?),
            (None, Some(tab), None) if !self.clear => Some(
                studio
                    .tabs
                    .iter()
                    .find(|t| t.id == tab)
                    .ok_or_else(|| eyre!("Unknown comparison tab"))?
                    .resource
                    .clone(),
            ),
            (None, None, Some(id)) if !self.clear => Some(Resource {
                job: Some(id),
                ..Resource::default()
            }),
            (None, None, None) if self.clear && self.split.is_none() => {
                let tab = studio.tab();
                tab.comparison = None;
                tab.navigate(Page::Viewport);
                return Ok(());
            }
            (None, None, None) if !self.clear && self.split.is_some() => None,
            _ => {
                eyre::bail!(
                    "Select one GLB, revision or tab, adjust the split, or clear the comparison"
                );
            }
        };
        let tab = studio.tab();
        let split = self
            .split
            .unwrap_or_else(|| tab.comparison.as_ref().map_or(50, |p| p.split));
        ensure!(split <= 100, "Split must be between 0 and 100");
        if tab.resource.glb.is_none() {
            let id = tab
                .resource
                .job
                .as_ref()
                .ok_or_else(|| eyre!("Open a primary GLB first"))?;
            tab.resource.glb = Some(client.retained_path(&client.result(id)?)?);
        }
        if let Some(resource) = target {
            tab.comparison = Some(Comparison::resolve(client, resource, split, cancel)?);
        } else {
            tab.comparison
                .as_mut()
                .ok_or_else(|| eyre!("Choose a comparison target before adjusting the divider"))?
                .split = split;
        }
        tab.navigate(Page::Compare);
        Ok(())
    }
}
