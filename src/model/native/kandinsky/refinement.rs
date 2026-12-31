use super::DecoderRequest;
use super::SurfaceReport;
use super::decoder::Decoder;
use super::lattice::Lattice;
use super::trace::Trace;
use super::voxel_level::VoxelLevel;
use crate::model::kandinsky::Flow;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

#[derive(Default)]
pub(super) struct Refinement {
    pub(super) refined: Option<i64>,
    pub(super) feature_side: Option<i64>,
    pub(super) feature_rows: Option<i64>,
    pub(super) queries: Option<i64>,
    pub(super) field_sha256: Option<String>,
    pub(super) surface: Option<SurfaceReport>,
}

impl DecoderRequest<'_> {
    pub(super) fn refine(
        &self,
        decoder: &Decoder<'_>,
        input: (&Tensor, &Tensor),
        trace: &mut Trace<'_>,
        notify: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Refinement> {
        let mut result = Refinement::default();
        let Some(levels) = self.levels else {
            return Ok(result);
        };
        let (part, max_active) = match self.stage {
            Flow::Coarse => ("anchors", 1_600_000),
            Flow::Detail => ("decode", 1_200_000),
        };
        let (coords, base, values) = decoder.sparse(input.0, input.1, trace, notify, cancel)?;
        ensure!(
            values.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Invalid sparse voxel logits"
        );
        let count = values.f_gt(0.)?.f_count_nonzero(None)?.f_int64_value(&[])?;
        ensure!(
            (1..=max_active).contains(&count),
            "Refinement produced {count} active voxels"
        );
        result.refined = Some(count);
        trace.output("active_xyz", &coords, cancel)?;
        trace.output("refinement", &values, cancel)?;
        if levels == 0 {
            return Ok(result);
        }
        let grid = VoxelLevel::original(&coords, base, decoder.resolution())?
            .pyramid(decoder, values, levels, trace, notify, cancel)?;
        result.feature_side = Some(grid.side);
        result.feature_rows = Some(grid.keys.size1()?);
        if levels == 3 {
            grid.observe(trace, part, cancel)?;
        }
        if self.field {
            let lattice = Lattice::build(grid, decoder, cancel)?;
            let field = decoder.field(lattice, part, trace, notify, cancel)?;
            if self.surface {
                notify(&Progress {
                    phase: format!("Kandinsky3D {} marching cubes", self.stage.name()),
                    ..Progress::default()
                });
                let surface = field.extract(decoder, cancel)?;
                result.surface = Some(surface.write(self.stage, self.output, cancel)?);
            }
            result.queries = Some(field.sdf.size1()?);
            result.field_sha256 = Some(field.digest);
        }
        Ok(result)
    }
}
