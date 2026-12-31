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

    /// Both generation buttons use the same validated settings as submission.
    #[cfg(feature = "desktop")]
    pub(crate) fn settings_issue(&self) -> Option<String> {
        if !self.generation_ready() {
            return None;
        }
        self.studio
            .current()
            .settings
            .for_backend(self.worker.backend)
            .validate_for(self.worker.backend)
            .err()
            .map(|issue| issue.to_string())
    }

    #[must_use]
    pub fn generation_ready(&self) -> bool {
        self.studio
            .current()
            .settings
            .profile
            .supports(self.worker.backend)
            && self.worker.running
            && !self.worker.stopping
            && self.worker.backend.generates()
            && self.worker.reason.is_none()
    }
}
