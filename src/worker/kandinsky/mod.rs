//! Guarded native generation. Intermediate tensors remain private to the
//! original submission. The standard worker audits and publishes the GLB.
mod history;
mod receipt;
#[cfg(test)]
mod revision_tests;
mod texture;
use super::Artifact;
use super::Reporter;
use crate::asset::Asset;
use crate::file_io;
use crate::model::kandinsky::Flow;
use crate::model::native::kandinsky as model;
use crate::model::native::kandinsky_headroom;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::JobSpec;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use history::History;
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

fn geometry(
    client: &Client,
    seed: u32,
    encoding: &Path,
    anchors: Option<&Path>,
    history: &mut History<'_>,
    notify: impl FnMut(&Progress) + Copy,
    cancel: &CancellationScope,
) -> Result<PathBuf> {
    let stage = if anchors.is_some() {
        Flow::Detail
    } else {
        Flow::Coarse
    };
    let (sampler, latent, decoder, vertices, faces) = match stage {
        Flow::Coarse => (
            "coarse-flow",
            "coarse_latents",
            "coarse-surface",
            "coarse_vertices",
            "coarse_faces",
        ),
        Flow::Detail => (
            "detail-flow",
            "detail_latents",
            "detail-surface",
            "detail_vertices",
            "detail_faces",
        ),
    };
    let latents = history.step(sampler, &[latent], Some(stage), |output, resume| {
        let request = model::FlowRequest {
            stage,
            encoding,
            anchors,
            seed,
            output,
            resume,
            until: None,
            trace: false,
            compare: None,
        };
        let report = model::sample(client, &request, notify, cancel)?;
        ensure!(report.completed, "Incomplete geometry trajectory");
        Ok(report.gpu)
    })?;
    history.step(decoder, &[vertices, faces], None, |output, _| {
        let request = model::DecoderRequest {
            stage,
            latents: &latents,
            anchors,
            output,
            levels: Some(3),
            field: true,
            surface: true,
            trace: false,
            compare: None,
        };
        Ok(model::decode(client, &request, notify, cancel)?.gpu)
    })
}

fn fresh_geometry(
    client: &Client,
    spec: &JobSpec,
    source: Vec<u8>,
    reporter: &Reporter,
    history: &mut History<'_>,
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    let settings = spec.settings;
    let seed = settings.seed;
    let notify = |p: &Progress| reporter.native(p, cancel);
    let encoding = history.step(
        "image",
        &[
            "detail_features",
            "detail_positions",
            "coarse_features",
            "coarse_positions",
        ],
        None,
        |output, _| {
            let request = model::EncodeRequest {
                image: &reporter.directory.join("source"),
                cuda: true,
                output: Some(output),
                trace: false,
                compare: None,
            };
            let result = model::encode_checked(client, &request, Some(source), notify, cancel)?;
            result
                .gpu
                .ok_or_else(|| eyre!("Missing ViT-H+ GPU receipt"))
        },
    )?;
    let coarse = geometry(client, seed, &encoding, None, history, notify, cancel)?;
    let anchors = history.step(
        "anchors",
        &["anchors", "shift", "scale"],
        None,
        |output, _| {
            let request = model::AnchorRequest {
                surface: &coarse,
                seed,
                output,
                compare: None,
            };
            Ok(model::anchors(client, &request, notify, cancel)?.gpu)
        },
    )?;
    let surface = geometry(
        client,
        seed,
        &encoding,
        Some(&anchors),
        history,
        notify,
        cancel,
    )?;
    let reduced = history.step("reduction", &["geometry.glb"], None, |output, _| {
        let report = model::finish(
            client,
            &model::FinishRequest {
                surface: &surface,
                output,
                triangles: settings.kandinsky.triangles,
                trace: false,
                capture_round: None,
            },
            notify,
            cancel,
        )?;
        let data = file_io::read(&output.join("geometry.glb"), cancel)?;
        ensure!(
            file_io::digest(&data, cancel)? == report.glb_sha256,
            "Changed geometry output"
        );
        Ok(report.gpu)
    })?;
    file_io::read(&reduced.join("geometry.glb"), cancel)
}

pub(super) fn generate(
    client: &Client,
    spec: &JobSpec,
    source: Vec<u8>,
    reporter: &Reporter,
    cancel: &CancellationScope,
) -> Result<Artifact> {
    let started = Instant::now();
    let settings = spec.settings.validate_for(Backend::NativeKandinsky)?;
    client.configuration()?.validate_generation(settings)?;
    // Cold worker budget includes the live 6 GiB floor.
    kandinsky_headroom(15 << 30)?;
    let mut history = History::open(client, spec, reporter, cancel)?;
    let geometry = if let Some(origin) = &spec.geometry_source {
        drop(source);
        history.retained_geometry(client, spec, origin)?
    } else {
        fresh_geometry(client, spec, source, reporter, &mut history, cancel)?
    };
    let bytes = if settings.kandinsky.textured() {
        kandinsky_headroom(2 << 30)?;
        let shape = Asset::decode(&geometry, cancel)?;
        ensure!(
            !shape.has_material(),
            "Expected untextured Kandinsky geometry"
        );
        drop(geometry);
        texture::generate(client, spec, reporter, shape, &mut history, cancel)?
    } else {
        geometry
    };
    Ok(Artifact {
        bytes,
        stage_seconds: history.seconds,
        gpu_stages: reporter.gpu_stages()?,
        worker_ms: Some(u64::try_from(started.elapsed().as_millis())?),
        warm: None,
        reused_decode: Some(history.restored.contains(&"detail-surface")),
        reused_index: None,
        reused_surface: spec.geometry_source.as_ref().map(|_| true),
        postprocess: None,
        export_timing: None,
    })
}
