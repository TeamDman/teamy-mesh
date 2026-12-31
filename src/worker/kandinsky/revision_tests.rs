//! Exercise retained-shape binding without a GPU, model cache or real media.
use super::History;
use super::Reporter;
use super::texture::checked_bake;
use crate::asset::Asset;
use crate::asset::Inspection;
use crate::file_io;
use crate::reconstruction::encode_target;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::JobId;
use crate::sdk::JobResult;
use crate::sdk::JobSnapshot;
use crate::sdk::JobSpec;
use crate::sdk::JobState;
use crate::sdk::ModelProfile;
use crate::sdk::Progress;
use crate::sdk::Settings;
use crate::sdk::Task;
use crate::sdk::replace;
use eyre::Result;
use std::collections::BTreeMap;
use std::fs;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;

const BARE: &[u8] = b"fixture bytes checked before GLB decode";

fn rejected<T>(result: Result<T>, reason: &str) -> Result<()> {
    let Err(error) = result else {
        return Err(eyre::eyre!("Expected a failed check for {reason}"));
    };
    assert!(error.to_string().contains(reason), "{error}");
    Ok(())
}

fn original(client: &Client, cancel: &CancellationScope) -> Result<JobSnapshot> {
    let id = JobId::new();
    let folder = client.job_dir(&id)?;
    fs::create_dir_all(&folder)?;
    let spec = JobSpec {
        task: Task::GenerateMesh,
        settings: Settings {
            profile: ModelProfile::Kandinsky3d,
            seed: 137,
            ..Settings::default()
        },
        input_sha256: file_io::digest(b"staged source", cancel)?,
        output: None,
        created_utc_ms: 1,
        generation: "test".into(),
        recovery_id: Some(id.clone()),
        geometry_source: None,
    };
    let mut job = JobSnapshot::new(id.clone(), &spec, 13);
    job.backend = Some(Backend::NativeKandinsky);
    job.state = JobState::Succeeded;
    job.result = Some(JobResult {
        version: 1,
        provider: job.provider.clone(),
        capability: spec.task,
        id: id.clone(),
        model: job.model.clone(),
        backend: job.backend,
        geometry_source: None,
        media_type: "model/gltf-binary".into(),
        handle: id.to_string(),
        path: folder.join("ignored-user-export.glb"),
        sha256: file_io::digest(BARE, cancel)?,
        review: vec![],
        inspection: Inspection::default(),
        stage_seconds: BTreeMap::new(),
        gpu_stages: vec![],
        worker_ms: None,
        warm: None,
        reused_decode: None,
        reused_index: None,
        reused_surface: None,
        postprocess: None,
        export_timing: None,
    });
    replace(&folder.join("request.json"), &spec)?;
    fs::write(folder.join("model.glb"), BARE)?;
    client.save(&job)?;
    Ok(job)
}

#[test]
fn a_changed_bake_cannot_commit_or_poison_a_retry() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let scratch = tempfile::tempdir()?;
        let client = Client::at(scratch.path())?;
        let job = original(&client, &cancel)?;
        let spec = client.spec(&job.id)?;
        let dir = client.job_dir(&job.id)?;
        let reporter = Reporter::new(Progress::default(), &dir);
        let mut history = History::open(&client, &spec, &reporter, &cancel)?;
        let points = [[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let glb = Asset::encode_geometry(&points, &faces, &cancel)?;
        let original = Asset::decode(&glb, &cancel)?;
        let mut material = Asset::decode(&glb, &cancel)?;
        material.has_material = true;
        material.uv = vec![[0., 0.], [1., 0.], [0., 1.], [1., 1.]];
        let mut bake = |mesh: &Asset| {
            history.record("texture-bake", &["model.glb"], None, |path, _| {
                let bytes = encode_target(mesh, mesh.maps(), &cancel)?;
                file_io::write_new(&path.join("model.glb"), &bytes, &cancel)?;
                let hash = file_io::digest(&bytes, &cancel)?;
                checked_bake(path, Some(&hash), Some(&original), &reporter, &cancel)?;
                Ok(None)
            })
        };
        let receipt = dir.join("kandinsky-v1/texture-bake/completed.json");
        material.faces[0].swap(0, 1);
        rejected(bake(&material), "changed geometry at face 0")?;
        assert!(!receipt.try_exists()?);
        material.faces[0].swap(0, 1);
        material.positions[1][0] = 0.75;
        rejected(bake(&material), "changed geometry at face 0")?;
        assert!(!receipt.try_exists()?);
        material.positions[1][0] = 1.;
        let completed = bake(&material)?;
        assert!(receipt.is_file());
        checked_bake(&completed, None, Some(&original), &reporter, &cancel)?;
        Ok(())
    })
}

#[test]
fn texture_revision_verifies_only_the_bound_private_shape_and_matching_settings() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let scratch = tempfile::tempdir()?;
        let client = Client::at(scratch.path())?;
        let mut job = original(&client, &cancel)?;
        let mut spec = client.geometry_revision(&job.id)?;
        assert!(spec.recovery_id.is_none());
        assert!(spec.settings.kandinsky.textured() && !job.settings.kandinsky.textured());
        let origin = spec
            .geometry_source
            .clone()
            .ok_or_else(|| eyre::eyre!("Missing shape"))?;
        let id = JobId::new();
        let dir = client.job_dir(&id)?;
        fs::create_dir(&dir)?;
        spec.recovery_id = Some(id);
        replace(&dir.join("request.json"), &spec)?;
        let reporter = Reporter::new(Progress::default(), &dir);
        let mut history = History::open(&client, &spec, &reporter, &cancel)?;
        assert_eq!(history.retained_geometry(&client, &spec, &origin)?, BARE);
        let mut mismatch = spec.clone();
        mismatch.settings.seed += 1;
        rejected(
            history.retained_geometry(&client, &mismatch, &origin),
            "conditioning changed",
        )?;
        mismatch = spec.clone();
        mismatch.geometry_source = None;
        rejected(
            History::open(&client, &mismatch, &reporter, &cancel),
            "Mismatched retry chain",
        )?;
        let prior = client.job_dir(&job.id)?;
        assert!(!prior.join("kandinsky-v1").try_exists()?);
        fs::write(prior.join("model.glb"), b"modified")?;
        fs::write(prior.join("ignored-user-export.glb"), BARE)?;
        rejected(
            history.retained_geometry(&client, &spec, &origin),
            "retained geometry GLB changed",
        )?;
        job.state = JobState::Cancelled;
        client.save(&job)?;
        rejected(
            client.geometry_revision(&job.id),
            "geometry-only generation",
        )?;
        Ok(())
    })
}
