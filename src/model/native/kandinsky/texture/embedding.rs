use super::super::parameters::Parameters;
use super::GPU;
use super::LOW;
use eyre::Result;
use eyre::ensure;
use tch::Kind;
use tch::Tensor;

fn feature(input: &Tensor, half: i64) -> Result<Tensor> {
    let exponents = Tensor::f_arange(half, (Kind::Float, GPU))?
        .f_mul_scalar(-(10_000_f64.ln()))?
        .f_div_scalar(half)?;
    let angles = input
        .f_view([-1, 1])?
        .f_to_kind(Kind::Float)?
        .f_mul(&exponents.f_exp()?)?;
    Ok(Tensor::f_cat(&[angles.f_cos()?, angles.f_sin()?], 1)?
        .f_view([1, -1])?
        .f_to_kind(LOW)?)
}

pub(super) fn time(weights: &Parameters, t: &Tensor) -> Result<Tensor> {
    let embed = |x: Tensor, component: &str| -> Result<Tensor> {
        let root = format!("time_condition_embed.{component}_embedder");
        let hidden = weights.linear(&x, &format!("{root}.linear_1"), true, LOW)?;
        weights.linear(&hidden.f_silu()?, &format!("{root}.linear_2"), true, LOW)
    };
    let sizes = Tensor::f_from_slice(&[1536_f32, 1024., 0., 0., 1536., 1024.])?.f_to_device(GPU)?;
    let timesteps = embed(feature(t, 2048)?, "timestep")?;
    let condition = embed(feature(&sizes, 128)?, "condition")?;
    Ok(timesteps.f_add(&condition)?.f_silu()?)
}

pub(super) fn patch(weights: &Parameters, x: &Tensor) -> Result<Tensor> {
    let (batch, channels, h, w) = x.size4()?;
    ensure!(
        batch == 1 && channels == 64 && matches!((h, w), (192, 128) | (64, 64)),
        "Invalid view patches"
    );
    let grid = x
        .f_reshape([1, 64, h / 2, 2, w / 2, 2])?
        .f_permute([0, 2, 4, 1, 3, 5])?
        .f_reshape([1, -1, 256])?;
    weights.linear(&grid, "patch_embed.proj", true, LOW)
}

pub(super) fn project(weights: &Parameters, image: &Tensor, time: &Tensor) -> Result<Tensor> {
    let parts = weights
        .linear(time, "norm_out.linear", true, LOW)?
        .f_reshape([2, 1, 4096])?;
    let input = normalize(image, 4096)?
        .f_mul(&parts.f_get(0)?.f_add_scalar(1.)?)?
        .f_add(&parts.f_get(1)?)?;
    Ok(weights
        .linear(&input, "proj_out", true, LOW)?
        .f_narrow(1, 1024, 6144)?
        .f_reshape([1, 96, 64, 32, 2, 2])?
        .f_permute([0, 3, 1, 4, 2, 5])?
        .f_reshape([1, 32, 192, 128])?)
}

pub(super) fn normalize(input: &Tensor, dim: i64) -> Result<Tensor> {
    Ok(input
        .f_to_kind(Kind::Float)?
        .f_layer_norm::<&Tensor>([dim], None, None, 1e-5, false)?)
}
