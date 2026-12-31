use super::Comparison;
use super::ControlMode;
use super::CutoutDraft;
use super::Page;
use super::Resource;
use crate::asset::Asset;
use crate::file_io;
use crate::model::kandinsky::InputReport;
use crate::preview::Camera;
use crate::sdk::Client;
use crate::sdk::Settings;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use std::path::PathBuf;
use teamy_cancellation::CancellationScope;
use uuid::Uuid;

#[derive(Clone, Debug, Facet, PartialEq)]
pub struct Tab {
    pub id: String,
    pub resource: Resource,
    pub output: Option<PathBuf>,
    #[facet(default)]
    pub comparison: Option<Comparison>,
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub cutout: Option<CutoutDraft>,
    /// Only the original zero-based IDs persist, never model coordinates.
    #[facet(default, skip_serializing_if=Option::is_none)]
    pub pair: Option<[usize; 2]>,
    pub camera: Camera,
    pub settings: Settings,
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub prepared: Option<InputReport>,
    #[facet(default)]
    pub controls: ControlMode,
    pub page: Page,
    pub back: Vec<Page>,
    pub forward: Vec<Page>,
}
impl Tab {
    #[must_use]
    pub fn new(resource: Resource) -> Self {
        Self {
            id: Uuid::new_v4().simple().to_string(),
            resource,
            output: None,
            comparison: None,
            pair: None,
            cutout: None,
            camera: Camera::default(),
            settings: Settings::default(),
            prepared: None,
            controls: ControlMode::Basic,
            page: Page::Viewport,
            back: Vec::new(),
            forward: Vec::new(),
        }
    }
    #[must_use]
    pub fn displayed_comparison(&self) -> Option<&Comparison> {
        self.comparison
            .as_ref()
            .filter(|_| self.page == Page::Compare)
    }
    /// The saved studio and a live owner verify the same immutable revision.
    pub(crate) fn open_glb(
        &self,
        client: &Client,
        cancel: &CancellationScope,
    ) -> Result<(Asset, bool)> {
        if let Some(id) = &self.resource.job {
            let result = client.result(id)?;
            let bytes = file_io::read(&client.retained_path(&result)?, cancel)?;
            ensure!(
                file_io::digest(&bytes, cancel)? == result.sha256,
                "Stored revision failed its digest check"
            );
            Ok((
                Asset::decode(&bytes, cancel)?,
                result.inspection.overlaps.is_some(),
            ))
        } else {
            let path = self
                .resource
                .glb
                .as_deref()
                .ok_or_else(|| eyre!("Open a GLB first"))?;
            Ok((Asset::open(path, cancel)?, false))
        }
    }

    pub(crate) fn navigate(&mut self, page: Page) {
        if page != self.page {
            self.back.push(self.page);
            self.forward.clear();
            self.page = page;
        }
    }
    pub(crate) fn history(&mut self, forward: bool) {
        let (from, to) = if forward {
            (&mut self.forward, &mut self.back)
        } else {
            (&mut self.back, &mut self.forward)
        };
        if let Some(page) = from.pop() {
            to.push(self.page);
            self.page = page;
        }
    }
}
