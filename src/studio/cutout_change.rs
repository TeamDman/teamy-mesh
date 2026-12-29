use super::CutoutDraft;
use super::Page;
use super::Resource;
use super::Studio;
use crate::asset::Corner;
use crate::asset::Cutout;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use std::path::PathBuf;
use std::path::absolute;
use teamy_cancellation::CancellationScope;

/// Shared studio action. Changing the preview cannot change a generation
/// source. Saving creates a new PNG and opens its own source tab.
#[derive(Debug, Default, Clone, Facet)]
pub struct CutoutChange {
    pub image: Option<PathBuf>,
    pub corner: Option<Corner>,
    pub tolerance: Option<u8>,
    pub feather: Option<u8>,
    pub output: Option<PathBuf>,
    pub clear: bool,
}

impl CutoutChange {
    pub(super) fn apply(
        self,
        studio: &mut Studio,
        cancel: &CancellationScope,
    ) -> Result<Option<String>> {
        if self.clear {
            ensure!(
                self.image.is_none()
                    && self.corner.is_none()
                    && self.tolerance.is_none()
                    && self.feather.is_none()
                    && self.output.is_none(),
                "Use --clear by itself"
            );
            studio.tab().cutout = None;
            if studio.current().page == Page::Cutout {
                studio.tab().navigate(Page::Viewport);
            }
            return Ok(None);
        }
        let prior = studio
            .current()
            .cutout
            .as_ref()
            .filter(|_| self.image.is_none());
        let image = match self.image {
            Some(path) => absolute(path)?,
            None => prior
                .ok_or_else(|| eyre!("Select a PNG to preview first"))?
                .image
                .clone(),
        };
        let mut settings = prior.map_or_default(|item| item.report.settings);
        settings.corner = self.corner.unwrap_or(settings.corner);
        settings.tolerance = self.tolerance.unwrap_or(settings.tolerance);
        settings.feather = self.feather.unwrap_or(settings.feather);
        let cutout = Cutout::open(&image, settings, cancel)?;
        if let Some(draft) = prior {
            ensure!(
                draft.report.source_sha256 == cutout.report().source_sha256,
                "Source changed. Choose the PNG again"
            );
        }
        if let Some(output) = self.output {
            let output = absolute(output)?;
            let _ = cutout.save(&output, cancel)?;
            let resource = Resource::paths(Some(output), None)?;
            studio.open(resource, true);
            studio.tab().navigate(Page::Viewport);
            return Ok(Some(
                "Saved the new PNG and selected it as input".to_owned(),
            ));
        }
        studio.tab().cutout = Some(CutoutDraft {
            image,
            report: cutout.report().clone(),
        });
        studio.tab().navigate(Page::Cutout);
        Ok(None)
    }
}
