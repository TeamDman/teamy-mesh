use crate::file_io;
use crate::json::Node;
use crate::model::Precision;
use crate::model::SampleCheckpoint;
use crate::model::Schedule;
use crate::model::Stage;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet_value::Value;
use std::path::Path;
use teamy_cancellation::CancellationScope;

pub(super) struct Cells {
    pub side: usize,
    pub rows: Vec<usize>,
}

impl Cells {
    pub fn load(
        first: &SampleCheckpoint,
        plan: &Schedule,
        path: Option<&Path>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let anchor: Value = facet_json::from_str(include_str!("../../../reference/caddy.json"))?;
        let manifest: Value =
            facet_json::from_str(include_str!("../../../reference/weights.json"))?;
        let (side, image): (usize, &str) = match first.stage {
            Stage::Structure => (16, "conditioning512"),
            Stage::Shape512 => (32, "conditioning512"),
            Stage::Shape1024 | Stage::Texture => (64, "conditioning1024"),
        };
        let shape = (first.stage == Stage::Texture)
            .then(|| anchor.field("shape")?.string())
            .transpose()?;
        ensure!(
            first.variant == Variant::Turbo
                && first.precision == Precision::F32
                && first.seed == plan.seed
                && first.completed == 1
                && first.evaluation.is_none()
                && first.format == (if first.cuda { 2 } else { 1 })
                && first.conditioning_sha256 == anchor.field(image)?.string()?
                && first.weights_sha256 == manifest.field("turbo")?.field("sha256")?.string()?
                && first.shape_sha256.as_deref() == shape,
            "Expected the original controlled float32 Turbo caddy trajectory"
        );
        if side == 16 {
            ensure!(
                path.is_none() && first.occupancy_sha256.is_none() && first.tokens == 4096,
                "The dense structure stage uses implicit 16³ coordinates"
            );
            return Ok(Self {
                side,
                rows: (0..4096).collect(),
            });
        }
        let path = path.ok_or_else(|| eyre!("Supply the original {side}³ occupancy file"))?;
        let grid = anchor.field(if side == 32 { "grid32" } else { "grid64" })?;
        let digest = grid.field("sha256")?.string()?;
        let mask = file_io::read_limited(path, side.pow(3), cancel)?;
        ensure!(
            mask.len() == side.pow(3)
                && first.occupancy_sha256.as_deref() == Some(digest)
                && file_io::digest(&mask, cancel)? == digest
                && mask.iter().all(|&v| v <= 1),
            "Unexpected {side}³ caddy grid"
        );
        let rows = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v == 1).then_some(i))
            .collect::<Vec<_>>();
        ensure!(
            rows.len() == grid.index("count")? && rows.len() == first.tokens,
            "Wrong caddy token count"
        );
        Ok(Self { side, rows })
    }

    pub fn xyz(&self, token: usize) -> [usize; 3] {
        let position = self.rows[token];
        [
            position / (self.side * self.side),
            position / self.side % self.side,
            position % self.side,
        ]
    }
}
