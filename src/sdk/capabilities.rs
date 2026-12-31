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
                "Choose reference, native-cpu, native-cuda, native-cuda-full, native-cuda-bf16, native-cuda-bf16-vae, native-cuda-session or native-kandinsky with worker start".to_owned()
            })
        };
        let generation = Capability {
            capability: Task::GenerateMesh,
            ready: can_generate,
            model: Some(
                if worker.backend == Backend::NativeKandinsky {
                    "kandinsky3d"
                } else {
                    worker.loaded.unwrap_or(Variant::Turbo).model()
                }
                .to_owned(),
            ),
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
    fn unloaded_kandinsky_worker_advertises_the_selected_family() {
        let worker = WorkerStatus {
            running: true,
            backend: Backend::NativeKandinsky,
            ..WorkerStatus::default()
        };
        let report = Capabilities::from(&worker);
        assert!(report.capabilities[0].ready);
        assert_eq!(report.capabilities[0].model.as_deref(), Some("kandinsky3d"));
        assert_eq!(report.capabilities[1].model.as_deref(), Some("native-glb"));
    }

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
