use super::decode_request::DecodeRequest;
use super::decoded::check_output;
use super::guide::Guide;
use super::latent::Latent;
use crate::model::DecodeTarget;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

pub(super) struct Inputs {
    pub(super) latent: Latent,
    pub(super) guide: Guide,
    pub(super) guide_sha256: Option<String>,
}
impl Inputs {
    pub(super) fn prepare(req: &DecodeRequest, cancel: &CancellationScope) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        check_output(req.target, &req.output)?;
        let texture = req.target == DecodeTarget::Texture;

        ensure!(
            texture == req.guide.is_some(),
            "Only texture requires a surface subdivision guide"
        );
        let side = if req.target == DecodeTarget::Cascade {
            32
        } else {
            64
        };
        let latent = Latent::read(
            &req.occupancy,
            &req.latent,
            side,
            texture,
            req.precision,
            cancel,
        )?;
        let (guide, guide_sha256) = if let Some(path) = &req.guide {
            let (guide, digest) =
                Guide::read(path, &latent.occupancy_sha256, &latent.grid, cancel)?;
            (guide, Some(digest))
        } else {
            (Guide::default(), None)
        };

        Ok(Self {
            latent,
            guide,
            guide_sha256,
        })
    }
}
