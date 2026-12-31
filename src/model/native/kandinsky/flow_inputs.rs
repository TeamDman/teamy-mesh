use super::FlowCheckpoint;
use super::FlowRequest;
use super::TensorInfo;
use crate::model::kandinsky::Flow;
use crate::model::kandinsky::coarse_positions;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct FlowInputs {
    pub(super) features: Tensor,
    pub(super) positions: Tensor,
    pub(super) coordinates: Tensor,
    pub(super) restart: Option<Tensor>,
    pub(super) checkpoint: FlowCheckpoint,
    pub(super) until: u16,
}
impl FlowInputs {
    pub(super) fn open(request: &FlowRequest<'_>, cancel: &CancellationScope) -> Result<Self> {
        let stage = request.stage;
        let name = stage.name();
        let until = request.until.unwrap_or_else(|| stage.steps());
        ensure!(
            until > 0 && until <= stage.steps(),
            "Invalid {name} final step"
        );
        let expected = if stage == Flow::Coarse { 2309 } else { -1 };
        let (fs, features) = TensorInfo::read(
            request.encoding,
            &format!("{name}_features"),
            &[expected, 1280],
            4101 * 1280,
            cancel,
        )?;
        let count = features.size2()?.0;
        ensure!(count > 5, "No image tokens after background masking");
        let (ps, positions) = TensorInfo::read(
            request.encoding,
            &format!("{name}_positions"),
            &[count, 2],
            4101 * 2,
            cancel,
        )?;
        ensure!(
            positions.f_abs()?.f_max()?.f_double_value(&[])? <= 1.
                && positions
                    .f_narrow(0, 0, 5)?
                    .f_count_nonzero(None)?
                    .f_int64_value(&[])?
                    == 0,
            "Image positions must be normalized with five zero prefix rows"
        );
        // Neither pinned flow uses the pooled CLS feature.
        let (spec, coordinates) = match stage {
            Flow::Coarse => {
                ensure!(
                    request.anchors.is_none(),
                    "Only the detail transformer consumes anchors"
                );
                (
                    None,
                    Tensor::f_from_slice(coarse_positions().as_flattened())?
                        .f_reshape([1, 7471, 3])?,
                )
            }
            Flow::Detail => {
                let folder = request
                    .anchors
                    .ok_or_else(|| eyre!("Detail requires --anchors"))?;
                let (info, values) =
                    TensorInfo::read(folder, "anchors", &[1, 32768, 3], 32768 * 3, cancel)?;
                ensure!(
                    values.f_abs()?.f_max()?.f_double_value(&[])? <= 1.1,
                    "Out-of-bounds detail anchors"
                );
                (Some(info), values)
            }
        };
        let mut checkpoint = FlowCheckpoint::initial(request, &fs, &ps, spec.as_ref());
        let restart = request
            .resume
            .map(|dir| checkpoint.restore(dir, until, cancel))
            .transpose()?;
        Ok(Self {
            features,
            positions,
            coordinates,
            restart,
            checkpoint,
            until,
        })
    }
}
