#[cfg(test)]
use super::Backend;
use super::Capability;
use super::Task;
use super::Variant;
use super::WorkerStatus;
use facet::Facet;
#[derive(Clone, Debug, Facet)]
pub struct Capabilities {
    pub version: u32,
    pub provider: String,
    pub capabilities: Vec<Capability>,
}
impl From<&WorkerStatus> for Capabilities {
    fn from(worker: &WorkerStatus) -> Self {
        let available = worker.running && !worker.stopping;
        let can_generate = available && worker.backend.generates() && worker.reason.is_none();
        let reason = || {
            worker.reason.clone().unwrap_or_else(|| {
                "Choose reference, native-cpu, native-cuda, native-cuda-full, native-cuda-bf16, native-cuda-bf16-vae or native-cuda-session with worker start".to_owned()
            })
        };
        let generation = Capability {
            capability: Task::GenerateMesh,
            ready: can_generate,
            model: Some(worker.loaded.unwrap_or(Variant::Turbo).model().to_owned()),
            reason: (!can_generate).then(reason),
        };
        let inspection = Capability {
            capability: Task::InspectMesh,
            ready: available,
            model: Some("native-glb".into()),
            reason: (!available).then(|| "Start a local Mesh worker".into()),
        };
        Self {
            version: 1,
            provider: "teamy-mesh".into(),
            capabilities: vec![generation, inspection],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_generation_guard_does_not_disable_cpu_inspection() {
        let status = WorkerStatus {
            running: true,
            backend: Backend::Reference,
            reason: Some("deferred".into()),
            ..WorkerStatus::default()
        };
        let report = Capabilities::from(&status);
        assert!(!report.capabilities[0].ready);
        assert_eq!(report.capabilities[0].reason.as_deref(), Some("deferred"));
        assert!(report.capabilities[1].ready);
    }
}
