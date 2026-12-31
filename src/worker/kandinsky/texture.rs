//! Each phase has an independent admission and a digest-verified receipt.
//! A texture request can only return after the final embedded maps are ready.
use super::history::History;
use crate::asset::Asset;
use crate::asset::SourceImage;
use crate::file_io;
use crate::model::kandinsky::TexturePhase;
use crate::model::kandinsky::bake::BakeRequest;
use crate::model::kandinsky::bake::Layout;
use crate::model::kandinsky::views::SixViews;
use crate::model::native::kandinsky as model;
use crate::model::native::kandinsky_headroom;
use crate::sdk::Client;
use crate::sdk::JobSpec;
use crate::sdk::Progress;
use crate::worker::Reporter;
use eyre::Result;
use eyre::ensure;
use std::path::Path;
use std::path::PathBuf;
use teamy_cancellation::CancellationScope;

fn phase(
    client: &Client,
    seed: u32,
    history: &mut History<'_>,
    stage: TexturePhase,
    input: &Path,
    notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<PathBuf> {
    let (key, outputs, steps): (_, &[_], _) = match stage {
        TexturePhase::Encode => (
            "texture-encode",
            &["model_input", "image_condition", "provenance.json"],
            None,
        ),
        TexturePhase::Sample => (
            "texture-flow",
            &["maps_step20", "provenance.json"],
            Some(20),
        ),
        TexturePhase::Decode => ("texture-decode", &["albedo", "material"], None),
    };
    history.record(key, outputs, steps, |output, resume| {
        let request = model::TextureRequest {
            phase: stage,
            input,
            output,
            resume,
            seed,
            trace: false,
            compare: None,
            until: None,
        };
        let result = model::texture(client, &request, notify, cancel)?;
        ensure!(
            result.seed_bound && result.completed_steps == steps,
            "Unverified or incomplete texture trajectory"
        );
        Ok(Some(result.gpu))
    })
}

// UV seams may duplicate vertices. Check the actual GLB corner positions,
// including their order and winding, without requiring the same indices.
fn verify_shape(before: &Asset, after: &Asset, cancel: &CancellationScope) -> Result<()> {
    ensure!(
        before.faces.len() == after.faces.len(),
        "Texture revision changed the face count"
    );
    let points = |asset: &Asset, face: [usize; 3]| {
        face.map(|index| asset.positions[index].map(f32::to_bits))
    };
    for (i, (&prior, &textured)) in before.faces.iter().zip(&after.faces).enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(
            points(before, prior) == points(after, textured),
            "Texture revision changed geometry at face {i}"
        );
    }
    Ok(())
}

/// Validate before committing the receipt. Restores use the same checks.
pub(super) fn checked_bake(
    path: &Path,
    expected: Option<&str>,
    prior: Option<&Asset>,
    reporter: &Reporter,
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    let bytes = file_io::read(&path.join("model.glb"), cancel)?;
    if let Some(hash) = expected {
        ensure!(
            file_io::digest(&bytes, cancel)? == hash,
            "Texture stage returned a changed mesh"
        );
    }
    let textured = Asset::decode(&bytes, cancel)?;
    ensure!(
        textured.has_material(),
        "Texture stage returned a bare mesh"
    );
    if let Some(before) = prior {
        reporter.stage("Kandinsky3D · verifying textured geometry")?;
        verify_shape(before, &textured, cancel)?;
    }
    Ok(bytes)
}

pub(super) fn generate(
    client: &Client,
    spec: &JobSpec,
    reporter: &Reporter,
    shape: Asset,
    history: &mut History<'_>,
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    let seed = spec.settings.seed;
    let notify = |p: &Progress| reporter.native(p, cancel);
    let layout = history.record(
        "texture-layout",
        &["points", "faces", "uv"],
        None,
        |dest, _| {
            kandinsky_headroom(2 << 30)?;
            Layout::write(&shape, dest, cancel)?;
            Ok(None)
        },
    )?;
    let views = history.record(
        "texture-views",
        &[
            "aligned.png",
            "normal",
            "position",
            "cosine",
            "depth",
            "world_to_camera",
        ],
        None,
        |dest, _| {
            kandinsky_headroom(1 << 30)?;
            let image = SourceImage::open(&reporter.directory.join("source"), cancel)?;
            ensure!(
                image.sha256() == spec.input_sha256,
                "Staged texture input changed"
            );
            let result = SixViews::render(&image, &shape, notify, cancel)?;
            result.save(dest, None, cancel)?;
            Ok(None)
        },
    )?;
    let saved_shape = spec.geometry_source.is_some().then_some(shape);
    let encoded = phase(
        client,
        seed,
        history,
        TexturePhase::Encode,
        &views,
        notify,
        cancel,
    )?;
    let trajectory = phase(
        client,
        seed,
        history,
        TexturePhase::Sample,
        &encoded,
        notify,
        cancel,
    )?;
    let sheets = phase(
        client,
        seed,
        history,
        TexturePhase::Decode,
        &trajectory,
        notify,
        cancel,
    )?;
    let mut validated = None;
    let baked = history.record("texture-bake", &["model.glb"], None, |dest, _| {
        kandinsky_headroom(3 << 30)?;
        let request = BakeRequest {
            layout: &layout,
            views: &views,
            maps: &sheets,
            output: dest,
            compare: None,
        };
        let result = request.bake(notify, cancel)?;
        validated = Some(checked_bake(
            dest,
            Some(&result.sha256),
            saved_shape.as_ref(),
            reporter,
            cancel,
        )?);
        Ok(None)
    })?;
    match validated {
        Some(bytes) => Ok(bytes),
        None => checked_bake(&baked, None, saved_shape.as_ref(), reporter, cancel),
    }
}
