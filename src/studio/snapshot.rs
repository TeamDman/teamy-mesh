#[cfg(feature = "desktop")]
use super::Page;
use super::Setup;
use super::Studio;
use crate::sdk::JobSnapshot;
use crate::sdk::JobVolume;
use crate::sdk::WorkerStatus;
use facet::Facet;
#[derive(Debug, Clone, Facet)]
pub struct Snapshot {
    pub studio: Studio,
    pub worker: WorkerStatus,
    pub setup: Option<Setup>,
    pub jobs: Vec<JobSnapshot>,
    pub notice: Option<String>,
}

impl Snapshot {
    /// Latest grid belonging to the selected revision.
    #[must_use]
    pub fn volume(&self) -> Option<&JobVolume> {
        let id = self.studio.current().resource.job.as_ref()?;
        self.jobs.iter().find(|job| &job.id == id)?.volume.as_ref()
    }
    #[cfg(feature = "desktop")]
    pub(crate) fn displayed_grid(&self) -> Option<&JobVolume> {
        if self.studio.current().page == Page::Volume {
            self.volume()
        } else {
            None
        }
    }

    #[must_use]
    pub fn generation_ready(&self) -> bool {
        self.worker.running
            && !self.worker.stopping
            && self.worker.backend.generates()
            && self.worker.reason.is_none()
    }
}
