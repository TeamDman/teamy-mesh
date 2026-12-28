use super::Comparison;
use super::Page;
use super::Resource;
use crate::preview::Camera;
use crate::sdk::Settings;
use facet::Facet;
use std::path::PathBuf;
use uuid::Uuid;

#[derive(Clone, Debug, Facet, PartialEq)]
pub struct Tab {
    pub id: String,
    pub resource: Resource,
    pub output: Option<PathBuf>,
    #[facet(default)]
    pub comparison: Option<Comparison>,
    pub camera: Camera,
    pub settings: Settings,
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
            camera: Camera::default(),
            settings: Settings::default(),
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
