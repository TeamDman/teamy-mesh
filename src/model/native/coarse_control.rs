//! Fixed comparison of the coarse network using the original isolated
//! caddy inputs. These digests identify synthetic observations, never weights.
use super::SampleRequest;
use crate::file_io;
use crate::model::Precision;
use crate::model::SampleCheckpoint;
use crate::model::Stage;
use crate::model::StructureEvaluation;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use teamy_cancellation::CancellationScope;

const CONDITION: &str = "767957348216b5379e5670bd18d07e609a3a8cd334964f19a4860eb3be8bdea3";
pub(super) const MASK: &str = StructureEvaluation::COARSE_GRID;
pub(super) const POSITIONS: i64 = 3280;

fn validate_schedule(request: &SampleRequest, control: StructureEvaluation) -> Result<()> {
    ensure!(
        control.tensor_euler()
            && request.stage == Stage::Shape512
            && request.variant == Variant::Turbo
            && request.seed == 42
            && request.precision == Precision::Bf16
            && request.occupancy.is_some()
            && request.until.is_none()
            && request.resume.is_none()
            && request.shape.is_none(),
        "Use the complete isolated Turbo shape512 caddy at seed 42 with --precision bf16 and --evaluation warp-euler, warp-spatial, warp-frequency or a corresponding FMA control"
    );
    Ok(())
}

/// Check the complete on-disk control before requesting a lease.
pub(super) fn validate(
    request: &SampleRequest,
    control: StructureEvaluation,
    cancel: &CancellationScope,
) -> Result<()> {
    validate_schedule(request, control)?;
    let path = request
        .occupancy
        .as_ref()
        .ok_or_else(|| eyre!("Missing coarse mask"))?;
    let mask = file_io::read_limited(path, 32 * 32 * 32, cancel)?;
    ensure!(
        file_io::digest(&mask, cancel)? == MASK,
        "Expected the pinned synthetic 32-cubed grid"
    );
    let image = file_io::read_limited(&request.conditioning, 1029 * 1024 * 4, cancel)?;
    ensure!(
        file_io::digest(&image, cancel)? == CONDITION,
        "Expected the isolated synthetic 512 features"
    );
    Ok(())
}

/// Confirm that the pass actually prepared these bytes, not a changed file.
pub(super) fn verify(checkpoint: &SampleCheckpoint) -> Result<()> {
    ensure!(
        checkpoint.stage == Stage::Shape512
            && checkpoint.cuda
            && checkpoint.precision == Precision::Bf16
            && checkpoint.tokens == usize::try_from(POSITIONS)?
            && checkpoint.occupancy_sha256.as_deref() == Some(MASK)
            && checkpoint.conditioning_sha256 == CONDITION
            && checkpoint.shape_sha256.is_none(),
        "Coarse control input changed after validation"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarse_control_excludes_other_recipes() -> Result<()> {
        let expected = SampleRequest {
            stage: Stage::Shape512,
            variant: Variant::Turbo,
            precision: Precision::Bf16,
            seed: 42,
            occupancy: Some("grid".into()),
            conditioning: "image".into(),
            output: "out".into(),
            until: None,
            resume: None,
            shape: None,
        };
        let mode = StructureEvaluation::WarpEuler;
        validate_schedule(&expected, mode)?;
        validate_schedule(&expected, StructureEvaluation::WarpSpatial)?;
        validate_schedule(&expected, StructureEvaluation::WarpFrequency)?;
        let _ = validate_schedule(&expected, StructureEvaluation::WarpMlp)
            .expect_err("wrong evaluation");
        for changed in [
            SampleRequest {
                stage: Stage::Structure,
                ..expected.clone()
            },
            SampleRequest {
                stage: Stage::Shape1024,
                ..expected.clone()
            },
            SampleRequest {
                variant: Variant::Stock,
                ..expected.clone()
            },
            SampleRequest {
                seed: 1,
                ..expected.clone()
            },
            SampleRequest {
                precision: Precision::F32,
                ..expected.clone()
            },
            SampleRequest {
                occupancy: None,
                ..expected.clone()
            },
            SampleRequest {
                until: Some(1),
                ..expected.clone()
            },
            SampleRequest {
                resume: Some("step-01.json".into()),
                ..expected.clone()
            },
            SampleRequest {
                shape: Some("unexpected.f32".into()),
                ..expected
            },
        ] {
            let _ = validate_schedule(&changed, mode).expect_err("unexpected schedule");
        }
        Ok(())
    }
}
