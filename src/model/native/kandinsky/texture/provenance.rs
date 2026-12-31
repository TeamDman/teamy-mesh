use super::TextureReport;
use super::TextureRequest;
use crate::file_io;
use crate::model::kandinsky::TensorInfo;
use crate::model::kandinsky::TexturePhase;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Raw reference arrays can be compared independently. Once a native
/// sampler or encoder records an identity, reject mismatched continuations.
#[derive(Debug, Facet)]
struct Provenance {
    version: u16,
    phase: TexturePhase,
    seed: u32,
    seed_bound: bool,
    steps: Option<u16>,
    outputs: Vec<(String, TensorInfo)>,
}
fn expected(phase: TexturePhase, steps: Option<u16>) -> Vec<String> {
    match phase {
        TexturePhase::Encode => vec!["model_input".into(), "image_condition".into()],
        TexturePhase::Sample => vec![format!("maps_step{}", steps.unwrap_or_default())],
        TexturePhase::Decode => vec!["albedo".into(), "material".into()],
    }
}
pub(super) fn check(request: &TextureRequest<'_>, cancel: &CancellationScope) -> Result<bool> {
    let (prior, steps) = match request.phase {
        TexturePhase::Encode => return Ok(true),
        TexturePhase::Sample => (TexturePhase::Encode, None),
        TexturePhase::Decode => (TexturePhase::Sample, Some(20)),
    };
    let path = request.input.join("provenance.json");
    if !path.try_exists()? {
        return Ok(false);
    }
    let bytes = file_io::read_limited(&path, 8192, cancel)?;
    let given: Provenance = facet_json::from_slice(&bytes)?;
    let names = expected(prior, steps);
    ensure!(
        given.version == 1
            && given.phase == prior
            && given.steps == steps
            && given.seed == request.seed
            && given.outputs.len() == names.len(),
        "Texture input came from a different phase, step or seed"
    );
    for (name, (key, info)) in names.into_iter().zip(given.outputs) {
        ensure!(name == key, "Unexpected texture output identity");
        let path = request.input.join(format!("{name}.json"));
        let meta: TensorInfo =
            facet_json::from_slice(&file_io::read_limited(&path, 4096, cancel)?)?;
        ensure!(meta == info, "Changed texture descriptor for {name}");
    }
    Ok(given.seed_bound)
}
pub(super) fn save(
    request: &TextureRequest<'_>,
    result: &TextureReport,
    cancel: &CancellationScope,
) -> Result<()> {
    let mut outputs = Vec::new();
    for key in expected(request.phase, result.completed_steps) {
        let row = result
            .tensors
            .iter()
            .find(|row| row.name == key)
            .ok_or_else(|| eyre::eyre!("Missing output {key}"))?;
        outputs.push((key, row.tensor.clone()));
    }
    let meta = Provenance {
        version: 1,
        phase: request.phase,
        seed: result.seed,
        seed_bound: result.seed_bound,
        steps: result.completed_steps,
        outputs,
    };
    file_io::write_new(
        &request.output.join("provenance.json"),
        facet_json::to_string(&meta)?.as_bytes(),
        cancel,
    )?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn phase_seed_and_descriptors_bind_a_native_continuation() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let scratch = tempfile::tempdir()?;
            let folder = scratch.path();
            let mut request = TextureRequest {
                phase: TexturePhase::Sample,
                input: folder,
                output: folder,
                compare: None,
                trace: false,
                seed: 42,
                until: None,
                resume: None,
            };
            assert!(!check(&request, &cancel)?);
            let info = TensorInfo {
                shape: vec![1],
                dtype: "torch.float32".into(),
                sha256: "0".repeat(64),
            };
            let mut meta = Provenance {
                version: 1,
                phase: TexturePhase::Encode,
                seed: 42,
                seed_bound: true,
                steps: None,
                outputs: Vec::new(),
            };
            for key in expected(TexturePhase::Encode, None) {
                file_io::write_new(
                    &folder.join(format!("{key}.json")),
                    facet_json::to_string(&info)?.as_bytes(),
                    &cancel,
                )?;
                meta.outputs.push((key, info.clone()));
            }
            file_io::write_new(
                &folder.join("provenance.json"),
                facet_json::to_string(&meta)?.as_bytes(),
                &cancel,
            )?;
            assert!(check(&request, &cancel)?);
            request.seed = 0;
            let _ = check(&request, &cancel)
                .expect_err("Reusing a different seed would corrupt the provenance");
            request.seed = 42;
            request.phase = TexturePhase::Decode;
            let _ = check(&request, &cancel).expect_err("Decode requires a completed trajectory");
            Ok(())
        })
    }
}
