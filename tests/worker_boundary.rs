#[path = "support/tetrahedron.rs"]
mod tetrahedron;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;
use teamy_mesh::asset::ExportPart;
use teamy_mesh::sdk::Backend;
use teamy_mesh::sdk::Client;
use teamy_mesh::sdk::JobId;
use teamy_mesh::sdk::JobSnapshot;
use teamy_mesh::sdk::JobState;
use teamy_mesh::sdk::Request;
use teamy_mesh::sdk::Settings;
use teamy_mesh::sdk::Task;
use teamy_mesh::studio::Action;
use teamy_mesh::studio::ExportTarget;

const EXE: &str = env!("CARGO_BIN_EXE_teamy-mesh");

fn until(client: &Client, id: &JobId, ready: impl Fn(&JobSnapshot) -> bool) -> JobSnapshot {
    let started = Instant::now();
    loop {
        let job = client.status(id).expect("read state");
        if ready(&job) {
            return job;
        }
        assert!(
            started.elapsed() < Duration::from_secs(15),
            "condition not reached for {job:?}"
        );
        thread::sleep(Duration::from_millis(5));
    }
}
fn done(client: &Client, id: &JobId) -> JobSnapshot {
    until(client, id, |j| j.state.terminal())
}

struct Worker(Client);
impl Drop for Worker {
    fn drop(&mut self) {
        CancellationToken::new()
            .with_scope(|scope| self.0.stop(&scope))
            .expect("confirm worker exit");
    }
}
fn exercise(test: impl FnOnce(&Client, &CancellationScope, &Path)) {
    let dir = tempfile::Builder::new()
        .prefix("mesh test ")
        .tempdir()
        .unwrap();
    let client = Client::at(dir.path().join("workspace 測")).unwrap();
    CancellationToken::new()
        .with_scope(|scope| {
            let status = client
                .start(Path::new(EXE), Backend::Inspect, 2, 20, &scope)
                .expect("detached inspection worker");
            let guard = Worker(client);
            assert!(status.running);
            assert_eq!(status.loaded, None);
            test(&guard.0, &scope, dir.path());
            Ok::<_, eyre::Report>(())
        })
        .expect("worker test scope");
}

#[test]
fn provider_can_submit_the_advertised_inspection_model() {
    exercise(|client, cancel, root| {
        let source = root.join("tetrahedron 測.glb");
        fs::write(&source, tetrahedron::mesh(1)).unwrap();
        let capability = client
            .capabilities()
            .unwrap()
            .capabilities
            .into_iter()
            .find(|c| c.capability == Task::InspectMesh)
            .unwrap();
        assert!(capability.ready);
        let submit = |model: &str| {
            Command::new(EXE)
                .env("TEAMY_MESH_HOME", client.home())
                .args([
                    "--output-format",
                    "json",
                    "job",
                    "submit",
                    "--capability",
                    "inspect-mesh",
                    "--model",
                    model,
                    "--file",
                ])
                .arg(&source)
                .output()
                .unwrap()
        };
        assert!(!submit("trellis-2-turbo").status.success());
        let model = capability.model.unwrap();
        let response = submit(&model);
        assert!(response.status.success(), "{response:?}");
        let job: JobSnapshot = facet_json::from_slice(&response.stdout).unwrap();
        assert_eq!(job.model, model);
        assert_eq!(done(client, &job.id).state, JobState::Succeeded);
        assert_eq!(client.result(&job.id).unwrap().model, model);
        let rejected = Command::new(EXE)
            .env("TEAMY_MESH_HOME", client.home())
            .args(["job", "texture", "--id", &job.id.to_string()])
            .output()
            .unwrap();
        assert!(!rejected.status.success());
        assert!(String::from_utf8_lossy(&rejected.stderr).contains("geometry-only"));
        assert_eq!(client.list(cancel).unwrap().len(), 1);
    });
}

#[test]
fn verified_submission_checks_the_exact_staged_bytes_before_queuing() {
    use sha2::Digest;
    use sha2::Sha256;
    exercise(|client, cancel, root| {
        let source = root.join("selected.glb");
        let input = tetrahedron::mesh(1);
        let digest = format!("{:X}", Sha256::digest(&input));
        fs::write(&source, &input).unwrap();
        let submit = |expected: &str| {
            Command::new(EXE)
                .env("TEAMY_MESH_HOME", client.home())
                .args([
                    "--output-format",
                    "json",
                    "job",
                    "submit",
                    "--expect-sha256",
                    expected,
                    "--glb",
                ])
                .arg(&source)
                .output()
                .unwrap()
        };
        assert!(!submit(&"0".repeat(64)).status.success());
        fs::write(&source, b"glTF changed").unwrap();
        let mismatch = client
            .submit_verified(Request::inspect(&source), &digest, cancel)
            .expect_err("must reject an edit between selection and submission");
        assert!(mismatch.to_string().contains("SHA-256 mismatch"));
        assert_eq!(client.list(cancel).unwrap().len(), 0);
        fs::write(&source, input).unwrap();
        let accepted = submit(&digest);
        assert!(accepted.status.success(), "{accepted:?}");
        let job: JobSnapshot = facet_json::from_slice(&accepted.stdout).unwrap();
        assert_eq!(done(client, &job.id).state, JobState::Succeeded);
        assert_eq!(
            client.result(&job.id).unwrap().sha256.to_uppercase(),
            digest
        );
    });
}

#[test]
fn real_worker_recovers_from_malformed_asset_and_preserves_revisions() {
    exercise(|c, cancel, root| {
        let source = root.join("vessel.glb");
        fs::write(&source, b"glTF").unwrap();
        let _ = c
            .start(Path::new(EXE), Backend::Inspect, 2, 20, cancel)
            .expect_err("second owner");
        let _ = c
            .submit(Request::generate(&source, Settings::default()), cancel)
            .expect_err("wrong backend");
        let bad = c.submit(Request::inspect(&source), cancel).unwrap();
        let failed = done(c, &bad.id);
        assert_eq!(failed.state, JobState::Failed);
        assert!(failed.error.unwrap().message.contains("GLB header"));
        let input = tetrahedron::mesh(1);
        fs::write(&source, &input).unwrap();
        let output = root.join("chosen folder");
        let submitted = c
            .submit(Request::inspect(&source).with_output(&output), cancel)
            .unwrap();
        fs::write(&source, b"changed after submission").unwrap();
        let job = done(c, &submitted.id);
        assert_eq!(job.state, JobState::Succeeded, "{job:?}");
        assert_eq!(
            job.bytes_processed,
            Some(u64::try_from(input.len()).unwrap())
        );
        assert_eq!(job.items_processed, Some(1));
        assert_eq!(job.progress.phase, job.stage);
        let result = c.result(&job.id).unwrap();
        assert!(result.review.is_empty(), "{result:?}");
        assert_eq!(result.media_type, "model/gltf-binary");
        assert_eq!(result.inspection.euler_characteristic, 2);
        assert!(result.path.starts_with(&output));
        assert_eq!(fs::read(&result.path).unwrap(), input);
        let response = Command::new(EXE)
            .env("TEAMY_MESH_HOME", c.home())
            .args([
                "--output-format",
                "json",
                "job",
                "status",
                "--id",
                &job.id.to_string(),
            ])
            .output()
            .unwrap();
        assert!(response.status.success(), "{response:?}");
        let cli: JobSnapshot = facet_json::from_slice(&response.stdout).unwrap();
        assert_eq!(cli, job);
        let other = c.retry(&job.id, cancel).unwrap();
        assert_ne!(other.id, job.id);
        let revision = done(c, &other.id);
        assert_eq!(revision.state, JobState::Succeeded);
        assert_eq!(c.result(&other.id).unwrap().sha256, result.sha256);
        check_retained_revision(c, cancel, root, &job, &input, &output);
        assert_eq!(c.list(cancel).unwrap().len(), 3);
        let generation = c.worker_status().expect("Live owner").generation;
        let stopped = c.stop(cancel).expect("Retirement acknowledgement");
        assert!(!stopped.running && !stopped.stopping);
        assert_eq!(stopped.generation, generation);
        assert_eq!(stopped.reason, None);
        assert_eq!(c.status(&other.id).unwrap().state, JobState::Succeeded);
        let _ = c
            .submit(Request::inspect(&source), cancel)
            .expect_err("must not start a worker");
    });
}

#[test]
fn worker_acknowledges_running_and_queued_cancellation_without_retiring() {
    exercise(|c, cancel, root| {
        let source = root.join("large.glb");
        fs::write(&source, tetrahedron::mesh(250_000)).unwrap();
        let small = root.join("small.glb");
        fs::write(&small, tetrahedron::mesh(1)).unwrap();
        let first = c.submit(Request::inspect(&source), cancel).unwrap();
        until(c, &first.id, |j| j.state == JobState::Running);
        let queued = c.submit(Request::inspect(&small), cancel).unwrap();
        let full = c
            .submit(Request::inspect(&small), cancel)
            .expect_err("capacity includes running job");
        assert!(full.to_string().contains("queue full"), "{full}");
        assert_eq!(
            c.cancel(&queued.id, cancel).unwrap().state,
            JobState::Cancelled
        );
        assert_eq!(
            c.cancel(&first.id, cancel).unwrap().state,
            JobState::Cancelling
        );
        let sibling = c.submit(Request::inspect(&small), cancel).unwrap();
        let aborted = done(c, &first.id);
        assert_eq!(aborted.state, JobState::Cancelled, "{aborted:?}");
        assert!(aborted.result.is_none());
        assert_eq!(done(c, &sibling.id).state, JobState::Succeeded);
        assert_eq!(
            c.cancel(&first.id, cancel).unwrap().state,
            JobState::Cancelled
        );
        assert_eq!(c.list(cancel).unwrap().len(), 3);
    });
}

#[test]
fn interrupted_publication_retains_a_verified_provider_result() {
    exercise(|c, cancel, root| {
        let source = root.join("sample.glb");
        let mesh = tetrahedron::mesh(2);
        fs::write(&source, &mesh).unwrap();
        let obstacle = root.join("regular file");
        fs::write(&obstacle, b"existing").unwrap();
        let output = obstacle.join("subdir");
        let job = c
            .submit(Request::inspect(&source).with_output(output), cancel)
            .unwrap();
        let state = done(c, &job.id);
        assert_eq!(state.state, JobState::Partial, "{state:?}");
        assert_eq!(state.error.unwrap().code, "export");
        let result = c.result(&job.id).unwrap();
        assert_eq!(result.inspection.nonmanifold_edges, 6);
        assert_eq!(result.path.file_name().unwrap(), "review.glb");
        assert_eq!(fs::read(obstacle).unwrap(), b"existing");
        assert_eq!(fs::read(result.path).unwrap(), mesh);
    });
}

fn check_retained_revision(
    c: &Client,
    cancel: &CancellationScope,
    root: &Path,
    job: &JobSnapshot,
    input: &[u8],
    output: &Path,
) {
    let result = c.result(&job.id).unwrap();
    assert_eq!(result.stage_seconds.len(), 0);
    // Changes to a user-facing export must not change revision history.
    fs::write(&result.path, b"moved or replaced").unwrap();
    let studio = c
        .edit_studio(Action::Job(job.id.clone()), None, cancel)
        .unwrap();
    let selected = studio.studio.current();
    assert_eq!(selected.output.as_deref(), Some(output));
    let retained = selected.resource.glb.as_ref().unwrap();
    assert!(retained.starts_with(c.home()));
    assert_eq!(fs::read(retained).unwrap(), input);
    let studio_copy = root.join("studio-copy.glb");
    c.edit_studio(
        Action::Export(ExportTarget {
            output: studio_copy.clone(),
            part: ExportPart::Model,
        }),
        Some(studio.studio.revision),
        cancel,
    )
    .unwrap();
    assert_eq!(fs::read(studio_copy).unwrap(), input);
    let copy = root.join("copy.glb");
    c.export(&job.id, &copy, ExportPart::Model, cancel).unwrap();
    let _ = c
        .export(&job.id, &copy, ExportPart::Model, cancel)
        .expect_err("existing file");
    assert_eq!(fs::read(&copy).unwrap(), input);
    fs::write(
        c.home()
            .join("jobs")
            .join(job.id.to_string())
            .join("model.glb"),
        b"changed",
    )
    .unwrap();
    let _ = c
        .export(
            &job.id,
            &root.join("corrupt.glb"),
            ExportPart::Model,
            cancel,
        )
        .expect_err("tampered");
    let _ = c
        .edit_studio(
            Action::Export(ExportTarget {
                output: root.join("studio-corrupt.glb"),
                part: ExportPart::Model,
            }),
            None,
            cancel,
        )
        .expect_err("tampered revision");
    // A changed retained input must fail before the new revision reaches the queue.
    let saved = c
        .home()
        .join("jobs")
        .join(job.id.to_string())
        .join("source");
    let mut modified = input.to_vec();
    modified.push(0);
    fs::write(saved, modified).unwrap();
    let error = c
        .retry(&job.id, cancel)
        .expect_err("changed retained input");
    assert!(error.to_string().contains("retained input changed"));
}
