use super::super::cuda_pass::CudaPass;
use super::super::warp::Warp;
use super::block::Block;
use super::flow_inputs::FlowInputs;
use super::parameters::Parameters;
use super::rotation::Rotation;
use super::trace::Trace;
use crate::model::kandinsky::Flow;
use eyre::Result;
use std::f64::consts::SQRT_2;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct DiT<'a> {
    net: Parameters,
    stage: Flow,
    kernel: Warp,
    pass: &'a CudaPass,
    positive: Tensor,
    negative: Tensor,
    object: Rotation,
    image: Rotation,
    omega: Tensor,
}

impl<'a> DiT<'a> {
    pub(super) fn prepare(
        inputs: &FlowInputs,
        net: Parameters,
        pass: &'a CudaPass,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let device = Device::Cuda(0);
        let stage = inputs.checkpoint.stage;
        let kernel = Warp::open(cancel)?;
        let coords = inputs.coordinates.f_select(0, 0)?.f_to_device(device)?;
        let object = Rotation::new(&coords, stage)?;
        let image = Rotation::new(&inputs.positions.f_to_device(device)?, stage)?;
        let features = inputs.features.f_to_device(device)?;
        let null = features.f_narrow(0, 0, 5)?.f_mul_scalar(0.)?;
        let positive = net.linear(&features, "dit.image_map", true, Kind::Half)?;
        let negative = net.linear(&null, "dit.image_map", true, Kind::Half)?;
        let omega = Tensor::f_arange_start_step(0, 512, 2, (Kind::Double, device))?
            .f_mul_scalar(-(10000_f64.ln()))?
            .f_div_scalar(512.)?
            .f_exp()?;
        pass.block(cancel)?;
        Ok(Self {
            net,
            stage,
            kernel,
            pass,
            positive,
            negative,
            object,
            image,
            omega,
        })
    }
    fn linear(&self, input: &Tensor, name: &str) -> Result<Tensor> {
        self.net
            .linear(input, &format!("dit.flow.{name}"), true, Kind::Half)
    }
    fn time_embedding(
        &self,
        t: f32,
        trace: &mut Option<&mut Trace<'_>>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let position = Tensor::f_from_slice(&[t])?
            .f_to_device(Device::Cuda(0))?
            .f_mul_scalar(10000.)?;
        let phase = position.f_unsqueeze(1)?.f_mul(&self.omega)?;
        let fourier = Tensor::f_cat(&[phase.f_cos()?, phase.f_sin()?], -1)?
            .f_to_kind(Kind::Float)?
            .f_mul_scalar(SQRT_2)?;
        let hidden = self.linear(&fourier, "time_embed0")?;
        let projected = self.linear(&hidden.f_silu()?, "time_embed1")?;
        if let Some(log) = trace {
            log.sample(self.stage.name(), "time_embed0", &hidden, cancel)?;
            log.sample(self.stage.name(), "time_embed1", &projected, cancel)?;
        }
        // The pinned configurations have no pooled image contribution.
        // Their FP32 zero pool promotes the time projection before SiLU.
        Ok(projected.f_to_kind(Kind::Float)?.f_silu()?)
    }
    pub(super) fn predict(
        &self,
        state: &Tensor,
        t: f32,
        positive: bool,
        mut trace: Option<&mut Trace<'_>>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let name = self.stage.name();
        let mut context = if positive {
            self.positive.shallow_clone()
        } else {
            self.negative.shallow_clone()
        };
        if let Some(log) = &mut trace {
            log.sample(name, "image", &context, cancel)?;
        }
        let time = self.time_embedding(t, &mut trace, cancel)?;
        let mut obj = self.linear(&state.f_select(0, 0)?, "patchify")?;
        let width = obj.size2()?.1;
        if let Some(log) = &mut trace {
            log.sample(name, "patchify", &obj, cancel)?;
        }
        for index in 0_u8..48 {
            self.pass.monitor(cancel)?;
            let block = Block {
                net: &self.net,
                kernel: &self.kernel,
                object: &self.object,
                image: &self.image,
                stage: name,
                index,
                width,
            };
            (obj, context) = block.forward(&obj, &context, &time, &mut trace, cancel)?;
        }
        let scale = self.linear(&time, "out_scale")?.f_add_scalar(1.)?;
        let shift = self.linear(&time, "out_shift")?;
        let normalized = self.kernel.centered(&obj)?.f_mul(&scale)?.f_add(&shift)?;
        let prediction = self.linear(&normalized, "unpatchify")?.f_unsqueeze(0)?;
        self.pass.block(cancel)?;
        Ok(prediction)
    }

    pub(super) fn denormalize(&self, state: &Tensor) -> Result<Tensor> {
        Ok(state
            .f_mul(self.net.get("dit.latstd")?)?
            .f_add(self.net.get("dit.latmean")?)?)
    }
    pub(super) fn close(self) -> Result<()> {
        self.kernel.close()
    }
}
