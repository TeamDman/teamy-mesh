use crate::file_io;
use crate::json::Node;
use crate::model::Precision;
use crate::model::SampleCheckpoint;
use crate::model::Stage;
use crate::model::StructureEvaluation;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use facet_value::Value;
use std::path::Path;
use teamy_cancellation::CancellationScope;

pub(super) struct NativeRun {
    pub cuda: bool,
    pub precision: Precision,
    pub conditioning_512: Vec<u8>,
    pub conditioning_1024: Vec<u8>,
    pub structure: Vec<u8>,
    pub occupancy_32: Vec<u8>,
    pub coarse: Vec<u8>,
    pub occupancy_64: Vec<u8>,
    pub fine: Vec<u8>,
    pub texture: Vec<u8>,
}

fn fixed(root: &Path, name: &str, count: usize, cancel: &CancellationScope) -> Result<Vec<u8>> {
    let data = file_io::read_limited(&root.join(name), count, cancel)?;
    ensure!(data.len() == count, "Wrong length in {name}");
    Ok(data)
}

fn read_terminal(
    root: &Path,
    stage: Stage,
    image: &[u8],
    grid: Option<&[u8]>,
    shape: Option<&[u8]>,
    cancel: &CancellationScope,
) -> Result<(SampleCheckpoint, Vec<u8>)> {
    let step = terminal(stage).0;
    let path = root.join(format!("flow-{stage:?}/step-{step:02}.json"));
    let pair = read_controlled(&path, stage, image, grid, shape, cancel)?;
    ensure!(
        pair.0.evaluation.is_none()
            || matches!(
                pair.0.format,
                4 | StructureEvaluation::BF16_FORMAT | StructureEvaluation::BF16_VAE_FORMAT
            ),
        "A worker trajectory cannot use a diagnostic checkpoint"
    );
    Ok(pair)
}

const fn terminal(stage: Stage) -> (usize, u32) {
    match stage {
        Stage::Structure => (12, 42),
        Stage::Shape512 | Stage::Shape1024 => (4, 42),
        Stage::Texture => (12, 43),
    }
}

pub(crate) fn read_controlled(
    path: &Path,
    stage: Stage,
    image: &[u8],
    grid: Option<&[u8]>,
    shape: Option<&[u8]>,
    cancel: &CancellationScope,
) -> Result<(SampleCheckpoint, Vec<u8>)> {
    read_step(path, stage, terminal(stage).0, image, grid, shape, cancel)
}

pub(super) fn read_step(
    path: &Path,
    stage: Stage,
    step: usize,
    image: &[u8],
    grid: Option<&[u8]>,
    shape: Option<&[u8]>,
    cancel: &CancellationScope,
) -> Result<(SampleCheckpoint, Vec<u8>)> {
    ensure!(
        path.extension().is_some_and(|ext| ext == "json"),
        "Expected a checkpoint JSON file"
    );
    let (last, seed) = terminal(stage);
    ensure!(
        (1..=last).contains(&step),
        "Step outside the pinned schedule"
    );
    let header = file_io::read_limited(path, 8192, cancel)?;
    let record: SampleCheckpoint = facet_json::from_slice(&header)?;
    let pinned: Value = facet_json::from_str(include_str!("../../reference/weights.json"))?;
    let weight = pinned.field("turbo")?.field("sha256")?.string()?;
    let tokens = if let Some(mask) = grid {
        ensure!(
            mask.iter().all(|&bit| bit <= 1),
            "Expected a binary native occupancy grid"
        );
        mask.iter().map(|&bit| usize::from(bit)).sum::<usize>()
    } else {
        4096
    };
    ensure!(
        (1..=32768).contains(&tokens)
            && record.tokens == tokens
            && record.stage == stage
            && record.variant == Variant::Turbo
            && record.seed == seed
            && record.completed == step
            && if let Some(mode) = record.evaluation {
                record.cuda
                    && record.precision == Precision::Bf16
                    && match record.format {
                        3 => mode.supports(stage, tokens),
                        4
                        | StructureEvaluation::BF16_FORMAT
                        | StructureEvaluation::BF16_VAE_FORMAT => {
                            let expected = if record.format == 4 {
                                StructureEvaluation::prior_worker(stage)
                            } else {
                                StructureEvaluation::bf16_worker(stage)
                            };
                            mode == expected
                                && StructureEvaluation::worker_extent(
                                    stage,
                                    tokens,
                                    record.occupancy_sha256.as_deref(),
                                )
                        }
                        _ => false,
                    }
            } else {
                record.format == (if record.cuda { 2 } else { 1 })
            }
            && record.weights_sha256 == weight
            && record.conditioning_sha256 == file_io::digest(image, cancel)?
            && record.occupancy_sha256
                == grid.map(|data| file_io::digest(data, cancel)).transpose()?
            && record.shape_sha256
                == shape
                    .map(|data| file_io::digest(data, cancel))
                    .transpose()?,
        "Native inputs disagree at {stage:?}"
    );
    let data = file_io::read_limited(&path.with_extension("f32"), tokens * 128, cancel)?;
    ensure!(
        data.len() == tokens * 128 && file_io::digest(&data, cancel)? == record.latent_sha256,
        "Native latent integrity failure at {stage:?}"
    );
    Ok((record, data))
}

impl NativeRun {
    pub fn read(root: &Path, cancel: &CancellationScope) -> Result<Self> {
        let conditioning_512 = fixed(root, "conditioning-512.f32", 1029 * 1024 * 4, cancel)?;
        let conditioning_1024 = fixed(root, "conditioning-1024.f32", 4101 * 1024 * 4, cancel)?;
        let occupancy_32 = fixed(root, "occupancy-32.u8", 32 * 32 * 32, cancel)?;
        let occupancy_64 = fixed(root, "decode-Cascade/occupancy-64.u8", 64 * 64 * 64, cancel)?;
        let (first, structure) = read_terminal(
            root,
            Stage::Structure,
            &conditioning_512,
            None,
            None,
            cancel,
        )?;
        let (second, coarse) = read_terminal(
            root,
            Stage::Shape512,
            &conditioning_512,
            Some(&occupancy_32),
            None,
            cancel,
        )?;
        let (third, fine) = read_terminal(
            root,
            Stage::Shape1024,
            &conditioning_1024,
            Some(&occupancy_64),
            None,
            cancel,
        )?;
        let (last, texture) = read_terminal(
            root,
            Stage::Texture,
            &conditioning_1024,
            Some(&occupancy_64),
            Some(&fine),
            cancel,
        )?;
        ensure!(
            [second, third, last]
                .iter()
                .all(|part| part.precision == first.precision
                    && part.cuda == first.cuda
                    && part.format == first.format),
            "Do not combine distinct native flow modes"
        );
        Ok(Self {
            cuda: first.cuda,
            precision: first.precision,
            conditioning_512,
            conditioning_1024,
            structure,
            occupancy_32,
            coarse,
            occupancy_64,
            fine,
            texture,
        })
    }
}
