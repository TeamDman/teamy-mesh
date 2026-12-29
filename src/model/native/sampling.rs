use super::SampleCheckpoint;
use super::SampleRequest;
use super::comparison::values;
use super::euler::noise;
use super::spatial_rotation::SpatialRotation;
use crate::file_io;
use crate::json::Node;
use crate::model::Role;
use crate::model::Schedule;
use crate::model::Stage;
use crate::model::StructureEvaluation;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet_value::Value;
use sha2::Digest;
use sha2::Sha256;
use std::fmt;
use std::path::Path;
use std::path::PathBuf;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// Validated, single-use flow input. Preparation checks all inputs and the resume
/// descriptor before the potentially expensive weight read.
pub struct Sampling {
    pub(super) checkpoint: SampleCheckpoint,
    pub(super) plan: Schedule,
    pub(super) last: usize,
    pub(super) state: Tensor,
    pub(super) image: Tensor,
    pub(super) shape: Option<Tensor>,
    pub(super) rotation: SpatialRotation,
    pub(super) output: PathBuf,
    pub(super) recovery: Option<PathBuf>,
}
impl fmt::Debug for Sampling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sampling")
            .field("stage", &self.plan.stage)
            .field("after", &self.checkpoint.completed)
            .field("until", &self.last)
            .field("tokens", &self.checkpoint.tokens)
            .finish_non_exhaustive()
    }
}

fn tensor(path: &Path, dims: [i64; 3], cancel: &CancellationScope) -> Result<(Tensor, String)> {
    let count = usize::try_from(dims.into_iter().product::<i64>())? * 4;
    let bytes = file_io::read_limited(path, count, cancel)?;
    ensure!(
        bytes.len() == count && values(&bytes).all(f64::is_finite),
        "Expected finite little-endian f32 {dims:?} in {}",
        path.display()
    );
    let digest = format!("{:x}", Sha256::digest(&bytes));
    Ok((
        Tensor::f_from_data_size(&bytes, &dims, Kind::Float)?,
        digest,
    ))
}

pub(super) fn coordinates(
    mask: &[u8],
    side: usize,
    cancel: &CancellationScope,
) -> Result<Vec<i32>> {
    ensure!(
        matches!(side, 32 | 64) && mask.len() == side.pow(3),
        "Expected a binary {side}³ occupancy grid"
    );
    let mut xyz = Vec::new();
    for (index, &flag) in mask.iter().enumerate() {
        if index % 4096 == 0 {
            cancel.bail_if_cancelled()?;
        }
        ensure!(flag <= 1, "Occupancy must contain only 0 and 1");
        if flag == 1 {
            xyz.extend([
                i32::try_from(index / (side * side))?,
                i32::try_from(index / side % side)?,
                i32::try_from(index % side)?,
            ]);
        }
    }
    ensure!(!xyz.is_empty(), "No occupied cells in grid");
    Ok(xyz)
}

fn grid(
    stage: Stage,
    path: Option<&Path>,
    cancel: &CancellationScope,
) -> Result<(usize, SpatialRotation, Option<String>)> {
    if stage == Stage::Structure {
        ensure!(
            path.is_none(),
            "The structure model takes no occupancy input"
        );
        return Ok((4096, SpatialRotation::dense()?, None));
    }
    let path = path.ok_or_else(|| eyre!("Sparse sampling requires an occupancy grid"))?;
    let side: usize = if stage == Stage::Shape512 { 32 } else { 64 };
    let mask = file_io::read_limited(path, side.pow(3), cancel)?;
    let xyz = coordinates(&mask, side, cancel)?;
    let n = xyz.len() / 3;
    // Keep attention and the projected sparse features inside a bounded CPU working set.
    ensure!(
        n <= if side == 32 { 16000 } else { 32768 },
        "{n} active cells exceed the CPU limit at {side}³"
    );
    let coords = Tensor::f_from_slice(&xyz)?.f_reshape([-1, 3])?;
    let digest = format!("{:x}", Sha256::digest(mask));
    Ok((n, SpatialRotation::new(&coords, 128)?, Some(digest)))
}

impl Sampling {
    /// # Errors
    /// Fails on invalid input size or values, a mismatched resume, a conflicting
    /// output, an unavailable CPU random generator or cancellation. A fresh
    /// pass uses the process-wide `LibTorch` RNG and requires `CUDA_VISIBLE_DEVICES=-1`.
    pub fn prepare(req: &SampleRequest, cancel: &CancellationScope) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        ensure!(
            cfg!(target_endian = "little"),
            "Expected a little-endian CPU host"
        );
        Self::prepare_on(req, None, None, cancel)
    }

    pub(super) fn prepare_on(
        req: &SampleRequest,
        pass: Option<&super::cuda_pass::CudaPass>,
        evaluation: Option<StructureEvaluation>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let plan = Schedule::new(req.stage, req.variant, req.seed)?;
        let last = req.until.unwrap_or(plan.steps.len());
        ensure!(
            last > 0 && last <= plan.steps.len(),
            "Choose an inclusive final step in 1..={}",
            plan.steps.len()
        );
        let kind = req.precision.kind();
        let (tokens, rotation, occupancy_sha256) =
            grid(req.stage, req.occupancy.as_deref(), cancel)?;
        let n = i64::try_from(tokens)?;
        let (shape, shape_sha256) = match (req.stage, req.shape.as_deref()) {
            (Stage::Texture, Some(path)) => {
                let (t, sha) = tensor(path, [1, 32, n], cancel)?;
                (Some(t.f_to_kind(kind)?.f_transpose(1, 2)?), Some(sha))
            }
            (Stage::Texture, None) => {
                eyre::bail!("Texture requires the 1024 shape latent");
            }
            (_, Some(_)) => {
                eyre::bail!("Only texture accepts a shape latent");
            }
            (_, None) => (None, None),
        };
        let patches = match req.stage {
            Stage::Structure | Stage::Shape512 => 1029,
            Stage::Shape1024 | Stage::Texture => 4101,
        };
        let (image, conditioning_sha256) = tensor(&req.conditioning, [1, patches, 1024], cancel)?;
        let role = match plan.variant {
            Variant::Turbo => Role::Turbo,
            Variant::Stock => Role::Stock,
        };
        let manifest: Value =
            facet_json::from_str(include_str!("../../../reference/weights.json"))?;
        let mut checkpoint = SampleCheckpoint {
            format: match (pass.is_some(), evaluation.is_some()) {
                (true, true) => 3,
                (true, false) => 2,
                (false, false) => 1,
                (false, true) => {
                    eyre::bail!("CUDA controls require a guarded CUDA pass");
                }
            },
            cuda: pass.is_some(),
            evaluation,
            stage: req.stage,
            variant: req.variant,
            seed: plan.seed,
            precision: req.precision,
            conditioning_sha256,
            occupancy_sha256,
            shape_sha256,
            tokens,
            weights_sha256: manifest
                .field(role.name())?
                .field("sha256")?
                .string()?
                .to_owned(),
            completed: 0,
            latent_sha256: String::new(),
        };
        let state = if let Some(path) = &req.resume {
            let (after, bytes) = checkpoint.read(path, cancel)?;
            ensure!(
                after > 0 && after < last,
                "Resume step must precede the requested final step"
            );
            checkpoint.completed = after;
            Tensor::f_from_data_size(&bytes, &[1, 32, n], Kind::Float)?
        } else {
            noise(
                plan.seed,
                n,
                pass,
                evaluation.is_some_and(StructureEvaluation::fused_normal),
                cancel,
            )?
        };
        SampleCheckpoint::preflight(&req.output, checkpoint.completed + 1, last)?;
        cancel.bail_if_cancelled()?;
        Ok(Self {
            checkpoint,
            plan,
            last,
            state,
            image: image.f_to_kind(kind)?,
            shape,
            rotation,
            output: req.output.clone(),
            recovery: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn coordinates_match_argwhere_order_and_refuse_empty_or_malformed_masks() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut mask = vec![0; 32 * 32 * 32];
            let _ = coordinates(&mask, 32, &scope).expect_err("empty");
            for i in [1, 32, 1024, 32767] {
                mask[i] = 1;
            }
            assert_eq!(
                coordinates(&mask, 32, &scope)?,
                [0, 0, 1, 0, 1, 0, 1, 0, 0, 31, 31, 31]
            );
            mask[0] = 2;
            let _ = coordinates(&mask, 32, &scope).expect_err("not binary");
            let _ = coordinates(&mask, 64, &scope).expect_err("wrong dimensions");
            Ok(())
        })
    }
}
