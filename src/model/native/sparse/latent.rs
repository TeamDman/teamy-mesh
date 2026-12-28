#![expect(
    clippy::excessive_precision,
    reason = "Preserve the published latent normalization constants verbatim"
)]
use super::super::comparison::values;
use super::grid::Grid;
use crate::file_io;
use crate::model::Precision;
use eyre::Result;
use eyre::ensure;
use sha2::Digest;
use sha2::Sha256;
use std::path::Path;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

// The public per-channel latent format constants from the pinned Trellis2ShapeSLAT
// and Trellis2TexSLAT definitions. See docs/native.md for the exact revision.
const SHAPE_MEAN: [f32; 32] = [
    0.781_296, 0.018_091, -0.495_192, -0.558_457, 1.060_530, 0.093_252, 1.518_149, -0.933_218,
    -0.732_996, 2.604_095, -0.118_341, -2.143_904, 0.495_076, -2.179_512, -2.130_751, -0.996_944,
    0.261_421, -2.217_463, 1.260_067, -0.150_213, 3.790_713, 1.481_266, -1.046_058, -1.523_667,
    -0.059_621, 2.220_780, 1.621_212, 0.877_230, 0.567_247, -3.175_944, -3.186_688, 1.578_665,
];
const SHAPE_STD: [f32; 32] = [
    5.972_266, 4.706_852, 5.445_010, 5.209_927, 5.320_220, 4.547_237, 5.020_802, 5.444_004,
    5.226_681, 5.683_095, 4.831_436, 5.286_469, 5.652_043, 5.367_606, 5.525_084, 4.730_578,
    4.805_265, 5.124_013, 5.530_808, 5.619_001, 5.103_930, 5.417_670, 5.269_677, 5.547_194,
    5.634_698, 5.235_274, 6.110_351, 5.511_298, 6.237_273, 4.879_207, 5.347_008, 5.405_691,
];
const TEXTURE_MEAN: [f32; 32] = [
    3.501_659, 2.212_398, 2.226_094, 0.251_093, -0.026_248, -0.687_364, 0.439_898, -0.928_075,
    0.029_398, -0.339_596, -0.869_527, 1.038_479, -0.972_385, 0.126_042, -1.129_303, 0.455_149,
    -1.209_521, 2.069_067, 0.544_735, 2.569_128, -0.323_407, 2.293_000, -1.925_608, -1.217_717,
    1.213_905, 0.971_588, -0.023_631, 0.106_750, 2.021_786, 0.250_524, -0.662_387, -0.768_862,
];
const TEXTURE_STD: [f32; 32] = [
    2.665_652, 2.743_913, 2.765_121, 2.595_319, 3.037_293, 2.291_316, 2.144_656, 2.911_822,
    2.969_419, 2.501_689, 2.154_811, 3.163_343, 2.621_215, 2.381_943, 3.186_697, 3.021_588,
    2.295_916, 3.234_985, 3.233_086, 2.260_140, 2.874_801, 2.810_596, 3.292_720, 2.674_999,
    2.680_878, 2.372_054, 2.451_546, 2.353_556, 2.995_195, 2.379_849, 2.786_195, 2.775_190,
];

pub(super) struct Latent {
    pub(super) grid: Grid,
    pub(super) features: Tensor,
    pub(super) occupancy_sha256: String,
    pub(super) sample_sha256: String,
}

impl Latent {
    pub(super) fn read(
        mask_path: &Path,
        latent_path: &Path,
        side: u16,
        texture: bool,
        precision: Precision,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mask = file_io::read_limited(mask_path, usize::from(side).pow(3), cancel)?;
        let grid = Grid::from_mask(&mask, side, cancel)?;
        let count = grid.xyz.len();
        let bytes = file_io::read_limited(latent_path, 32 * count * 4, cancel)?;
        ensure!(
            bytes.len() == 32 * count * 4 && values(&bytes).all(f64::is_finite),
            "Expected a finite contiguous [1,32,{count},1] float32 latent"
        );
        let (mean, scale) = if texture {
            (&TEXTURE_MEAN, &TEXTURE_STD)
        } else {
            (&SHAPE_MEAN, &SHAPE_STD)
        };
        let features = Tensor::f_from_data_size(&bytes, &[32, i64::try_from(count)?], Kind::Float)?
            .f_transpose(0, 1)?
            .f_mul(&Tensor::f_from_slice(scale)?)?
            .f_add(&Tensor::f_from_slice(mean)?)?
            .f_to_kind(precision.kind())?
            .f_contiguous()?;
        Ok(Self {
            grid,
            features,
            occupancy_sha256: format!("{:x}", Sha256::digest(&mask)),
            sample_sha256: format!("{:x}", Sha256::digest(&bytes)),
        })
    }
}
