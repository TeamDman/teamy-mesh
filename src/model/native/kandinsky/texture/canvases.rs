use super::super::TensorInfo;
use crate::asset::png;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use std::path::Path;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const GPU: Device = Device::Cuda(0);

pub(super) struct Canvases {
    pub(super) source: Tensor,
    pub(super) mask: Tensor,
    pub(super) position: Tensor,
    pub(super) normal: Tensor,
}

impl Canvases {
    pub(super) fn load(folder: &Path, cancel: &CancellationScope) -> Result<Self> {
        let bytes = file_io::read_limited(&folder.join("aligned.png"), 4 * 1024 * 1024, cancel)?;
        let canvas = png(&bytes)?;
        ensure!(
            canvas.width() == 512 && canvas.height() == 512 && canvas.color().has_alpha(),
            "Expected a 512 square RGBA condition"
        );
        let rgba = Tensor::f_from_slice(canvas.into_rgba8().as_raw())?
            .f_view([512, 512, 4])?
            .f_to_kind(Kind::Float)?
            .f_div_scalar(255.)?
            .f_permute([2, 0, 1])?
            .f_to_device(GPU)?;
        let mask = rgba
            .f_narrow(0, 3, 1)?
            .f_gt(128. / 255.)?
            .f_to_kind(Kind::Float)?;
        let source = rgba
            .f_narrow(0, 0, 3)?
            .f_mul(&mask)?
            .f_unsqueeze(0)?
            .f_upsample_bilinear2d([512, 512], false, None, None)?
            .f_mul_scalar(2.)?
            .f_sub_scalar(1.)?;
        let mask = mask
            .f_unsqueeze(0)?
            .f_upsample_bilinear2d([512, 512], false, None, None)?
            .f_expand([1, 3, 512, 512], false)?;
        let sheet = |name: &str, low: f64| -> Result<Tensor> {
            let (_, value) =
                TensorInfo::read(folder, name, &[6, 512, 512, 3], 6 * 512 * 512 * 3, cancel)?;
            ensure!(
                value.f_min()?.f_double_value(&[])? >= low
                    && value.f_max()?.f_double_value(&[])? <= 1.,
                "Unexpected {name} range"
            );
            Ok(value
                .f_view([3, 2, 512, 512, 3])?
                .f_permute([4, 0, 2, 1, 3])?
                .f_contiguous()?
                .f_view([1, 3, 1536, 1024])?
                .f_to_device(GPU)?)
        };
        let position = sheet("position", -1.)?;
        let normal = sheet("normal", 0.)?.f_mul_scalar(2.)?.f_sub_scalar(1.)?;
        Ok(Self {
            source,
            mask,
            position,
            normal,
        })
    }
    pub(super) fn material(&self) -> Result<Tensor> {
        let bg = self
            .normal
            .f_eq(-1.)?
            .f_all_dim(1, true)?
            .f_to_kind(Kind::Float)?;
        let roughness = bg.f_mul_scalar(-2.)?.f_add_scalar(1.)?;
        let negative = bg.f_ones_like()?.f_neg()?;
        Ok(Tensor::f_cat(&[&negative, &roughness, &negative], 1)?)
    }
}
