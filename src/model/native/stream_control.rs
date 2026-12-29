//! Synthetic high-resolution input contract. This mode runs a distinct
//! CPU-staged graph. The ordinary in-core CUDA sampler keeps its old bound.
use super::SampleRequest;
use crate::file_io;
use crate::model::Precision;
use crate::model::SampleCheckpoint;
use crate::model::Stage;
use crate::model::StructureEvaluation;
use crate::reference::read_controlled;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use teamy_cancellation::CancellationScope;

pub(super) const POSITIONS: usize = 13_469;
#[cfg(any(mesh_cuda_warp, test))]
pub(super) const PAGE: usize = 8192;
const CONDITION: &str = "148fdc52b0fe4a8b710203f00f2913c1a71f0ace6c322f6087c0483036e81a73";
pub(super) const MASK: &str = StructureEvaluation::FINE_GRID;
const SHAPE: &str = "a5d927efa94516f949ce4f46f1e809612ab6bec0a00a4c224ac0686066f62fa5";

fn schedule(request: &SampleRequest) -> Result<()> {
    ensure!(
        request.variant == Variant::Turbo
            && request.seed == 42
            && request.precision == Precision::Bf16
            && matches!(request.stage, Stage::Shape1024 | Stage::Texture)
            && request.occupancy.is_some()
            && request.shape.is_some() == (request.stage == Stage::Texture),
        "Use the pinned high-resolution Turbo caddy at seed 42 with --precision bf16"
    );
    Ok(())
}

pub(super) fn validate(
    request: &SampleRequest,
    evaluation: Option<StructureEvaluation>,
    cancel: &CancellationScope,
) -> Result<Option<String>> {
    schedule(request)?;
    let path = request
        .occupancy
        .as_ref()
        .ok_or_else(|| eyre!("Missing 64-cubed mask"))?;
    let mask = file_io::read_limited(path, 64 * 64 * 64, cancel)?;
    ensure!(
        file_io::digest(&mask, cancel)? == MASK,
        "Expected the pinned synthetic 64-cubed grid"
    );
    let image = file_io::read_limited(&request.conditioning, 4101 * 1024 * 4, cancel)?;
    ensure!(
        file_io::digest(&image, cancel)? == CONDITION,
        "Expected the isolated synthetic 1024 features"
    );
    if let Some(file) = &request.shape {
        let bytes = file_io::read_limited(file, POSITIONS * 128, cancel)?;
        let digest = file_io::digest(&bytes, cancel)?;
        if digest != SHAPE {
            ensure!(
                file.extension().is_some_and(|ext| ext == "f32"),
                "Expected an isolated shape or a native shape .f32 and adjacent descriptor"
            );
            let (parent, payload) = read_controlled(
                &file.with_extension("json"),
                Stage::Shape1024,
                &image,
                Some(&mask),
                None,
                cancel,
            )?;
            ensure!(
                evaluation.is_some_and(StructureEvaluation::streamed)
                    && parent.evaluation == evaluation
                    && bytes == payload,
                "Expected the complete native shape from the same evaluation"
            );
        }
        return Ok(Some(digest));
    }
    Ok(None)
}

pub(super) fn verify(state: &SampleCheckpoint, expected_shape: Option<&str>) -> Result<()> {
    ensure!(
        state.cuda
            && state.evaluation.is_some_and(StructureEvaluation::streamed)
            && state.format == 3
            && state.variant == Variant::Turbo
            && state.precision == Precision::Bf16
            && state.tokens == POSITIONS
            && state.occupancy_sha256.as_deref() == Some(MASK)
            && state.conditioning_sha256 == CONDITION
            && match state.stage {
                Stage::Shape1024 => state.shape_sha256.is_none() && state.seed == 42,
                Stage::Texture =>
                    expected_shape.is_some()
                        && state.shape_sha256.as_deref() == expected_shape
                        && state.seed == 43,
                _ => false,
            },
        "Streamed control input changed after validation"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bfloat16_pages_and_long_key_heads_stay_inside_working_set() {
        // Compare positions per activation and number of head rows per
        // kernel against already measured full passes, before CUDA load.
        let pages: Vec<_> = (0..POSITIONS)
            .step_by(PAGE)
            .map(|i| PAGE.min(POSITIONS - i))
            .collect();
        assert_eq!(pages, [8192, 5277]);
        assert!(pages.iter().all(|&n| n <= 13_422));
        assert!(pages.iter().sum::<usize>() * 3 <= 4096 * 12);
    }

    #[test]
    fn high_resolution_schedule_is_pinned_and_can_resume() -> Result<()> {
        let shape = SampleRequest {
            stage: Stage::Shape1024,
            variant: Variant::Turbo,
            seed: 42,
            precision: Precision::Bf16,
            conditioning: "image".into(),
            occupancy: Some("grid".into()),
            output: "out".into(),
            resume: Some("step-01.json".into()),
            until: Some(2),
            shape: None,
        };
        schedule(&shape)?;
        schedule(&SampleRequest {
            stage: Stage::Texture,
            shape: Some("shape".into()),
            ..shape.clone()
        })?;
        for invalid in [
            SampleRequest {
                stage: Stage::Shape512,
                ..shape.clone()
            },
            SampleRequest {
                stage: Stage::Texture,
                ..shape.clone()
            },
            SampleRequest {
                shape: Some("extra".into()),
                ..shape.clone()
            },
            SampleRequest {
                seed: 43,
                ..shape.clone()
            },
            SampleRequest {
                variant: Variant::Stock,
                ..shape.clone()
            },
            SampleRequest {
                precision: Precision::F32,
                ..shape.clone()
            },
            SampleRequest {
                occupancy: None,
                ..shape
            },
        ] {
            let _ = schedule(&invalid).expect_err("unexpected schedule");
        }
        Ok(())
    }
}
