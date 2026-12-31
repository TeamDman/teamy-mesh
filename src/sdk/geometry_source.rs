use super::Backend;
use super::Client;
use super::JobId;
use super::JobSnapshot;
use super::JobSpec;
use super::JobState;
use super::KandinskyOutput;
use super::ModelProfile;
use super::RetryMode;
use super::Task;
use super::retained_job::RetainedJob;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// A texture revision pins the exact bare GLB that its shape job published.
/// Consumers resolve the ID inside the same profile, never an external path.
#[derive(Clone, Debug, Facet, Eq, PartialEq)]
pub struct GeometrySource {
    pub id: JobId,
    pub sha256: String,
}

impl GeometrySource {
    #[must_use]
    pub fn short_id(&self) -> String {
        self.id.to_string().chars().take(8).collect()
    }
}

impl JobSnapshot {
    /// Only completed, untextured Kandinsky geometry can start this operation.
    #[must_use]
    pub fn can_add_textures(&self) -> bool {
        self.state == JobState::Succeeded
            && self.capability == Task::GenerateMesh
            && self.backend == Some(Backend::NativeKandinsky)
            && self.settings.profile == ModelProfile::Kandinsky3d
            && !self.settings.kandinsky.textured()
            && self.geometry_source.is_none()
            && self.result.as_ref().is_some_and(|result| {
                result.backend == self.backend
                    && result.model == self.model
                    && result.inspection.embedded_maps.is_empty()
                    && result.sha256.len() == 64
                    && result.sha256.bytes().all(|b| b.is_ascii_hexdigit())
            })
    }
}

impl Client {
    pub(crate) fn geometry_revision(&self, id: &JobId) -> Result<JobSpec> {
        let job = self.status(id)?;
        let mut spec = self.spec(id)?;
        ensure!(
            job.can_add_textures()
                && spec.task == job.capability
                && spec.settings == job.settings
                && spec.geometry_source.is_none()
                && spec.recovery_id.is_some(),
            "Choose a completed Kandinsky3D geometry-only generation"
        );
        let result = job
            .result
            .ok_or_else(|| eyre::eyre!("Missing geometry result"))?;
        spec.geometry_source = Some(GeometrySource {
            id: id.clone(),
            sha256: result.sha256,
        });
        spec.settings.kandinsky.output = KandinskyOutput::Textured;
        // A texture revision owns a new recovery chain. It never appends to
        // the shape job, even if that job itself was restored from a retry.
        spec.recovery_id = None;
        Ok(spec)
    }

    /// Generate two PBR maps for an existing Kandinsky geometry revision.
    /// Preserve its source, seed, shape, face budget and output folder.
    ///
    /// # Errors
    /// Rejects other job kinds, missing inputs and unavailable workers. The
    /// worker verifies the retained GLB digest before using any geometry.
    pub fn add_textures(&self, id: &JobId, cancel: &CancellationScope) -> Result<JobSnapshot> {
        cancel.bail_if_cancelled()?;
        let prior = RetainedJob {
            spec: self.geometry_revision(id)?,
            backend: Some(Backend::NativeKandinsky),
            mode: RetryMode::Fresh,
        };
        self.submit_retained(id, &prior, cancel)
    }
}
