use super::Resource;
use super::Tab;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use std::collections::HashSet;

/// Logical session. Switching sections keeps the resource, camera, settings and navigation stacks.
#[derive(Clone, Debug, Facet, PartialEq)]
pub struct Studio {
    pub revision: u64,
    pub tabs: Vec<Tab>,
    pub active: usize,
}

impl Default for Studio {
    fn default() -> Self {
        Self {
            revision: 0,
            tabs: vec![Tab::new(Resource::default())],
            active: 0,
        }
    }
}
impl Studio {
    pub(crate) fn advance(&mut self) -> Result<()> {
        self.revision = self
            .revision
            .checked_add(1)
            .ok_or_else(|| eyre!("Revision overflow"))?;
        Ok(())
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(self.active < self.tabs.len(), "Invalid saved tab index");
        let mut ids = HashSet::new();
        for tab in &self.tabs {
            ensure!(ids.insert(&tab.id), "Found duplicate tab id");
            if let Some([a, b]) = tab.pair {
                ensure!(
                    a != b && tab.resource.glb.is_some(),
                    "Invalid saved face pair"
                );
            }
            if let Some(peer) = &tab.comparison {
                peer.validate()?;
            }
            if let Some(cutout) = &tab.cutout {
                cutout.validate()?;
            }
            tab.camera.validate()?;
            tab.settings.validate()?;
        }
        Ok(())
    }
    #[must_use]
    pub fn current(&self) -> &Tab {
        &self.tabs[self.active]
    }
    pub(crate) fn tab(&mut self) -> &mut Tab {
        &mut self.tabs[self.active]
    }
    pub(crate) fn select(&mut self, id: &str) -> Result<()> {
        self.active = self
            .tabs
            .iter()
            .position(|t| t.id == id)
            .ok_or_else(|| eyre!("Tab has closed or does not belong to this session"))?;
        Ok(())
    }
    pub(crate) fn open(&mut self, resource: Resource, duplicate: bool) {
        if !duplicate
            && let Some(i) = self.tabs.iter().position(|t| {
                if resource.job.is_some() {
                    t.resource.job == resource.job
                } else {
                    t.resource == resource
                }
            })
        {
            self.active = i;
            return;
        }
        let mut tab = Tab::new(resource);
        tab.output.clone_from(&self.current().output);
        tab.settings = self.current().settings;
        if !duplicate && self.tabs.len() == 1 && self.current().resource == Resource::default() {
            self.tabs[0] = tab;
        } else {
            self.tabs.push(tab);
            self.active = self.tabs.len() - 1;
        }
    }
    pub(crate) fn close(&mut self, id: &str) -> Result<()> {
        let index = self
            .tabs
            .iter()
            .position(|t| t.id == id)
            .ok_or_else(|| eyre!("Unknown tab"))?;
        self.tabs.remove(index);
        if self.tabs.is_empty() {
            self.tabs.push(Tab::new(Resource::default()));
        }
        if index < self.active || self.active >= self.tabs.len() {
            self.active = self.active.saturating_sub(1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio::Page;
    #[test]
    fn same_basename_different_roots_keep_context() {
        let mut s = Studio::default();
        let a = Resource {
            glb: Some("a/model.glb".into()),
            ..Resource::default()
        };
        let b = Resource {
            glb: Some("b/model.glb".into()),
            ..Resource::default()
        };
        s.open(a.clone(), false);
        s.tab().navigate(Page::Topology);
        s.open(b, false);
        s.open(a.clone(), false);
        assert_eq!(s.tabs.len(), 2);
        assert_eq!(s.current().page, Page::Topology);
        s.tab().history(false);
        assert_eq!(s.current().page, Page::Viewport);
        s.tab().history(true);
        assert_eq!(s.current().page, Page::Topology);
        s.open(a, true);
        assert_eq!(s.tabs.len(), 3);
    }
}
