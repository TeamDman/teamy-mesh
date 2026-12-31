use super::super::TensorInfo;
use super::super::trace::Trace;
use super::TextureRequest;
use super::canvases::Canvases;
use super::vae::Vae;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use std::time::Instant;
use tch::Cuda;
use tch::Device;
use tch::Kind;
use tch::Tensor;

impl Vae<'_> {
    pub(super) fn conditions(
        &self,
        request: &TextureRequest<'_>,
        trace: &mut Trace<'_>,
        notify: &mut impl FnMut(&Progress),
    ) -> Result<()> {
        self.pass
            .before("Kandinsky3D texture conditioning", self.cancel)?;
        let started = Instant::now();
        let inputs = Canvases::load(request.input, self.cancel)?;
        Cuda::manual_seed(u64::from(request.seed));
        let mut progress = Progress {
            phase: "Kandinsky3D texture conditions".into(),
            eta_basis: EtaBasis::Items,
            items_total: Some(6),
            ..Progress::default()
        };
        notify(&progress);
        let mut encode = |name: &str, input: &Tensor| -> Result<Tensor> {
            self.pass.monitor(self.cancel)?;
            if name != "discard" {
                trace.record(&format!("canvas_{name}"), input, false, self.cancel)?;
            }
            let latent = self.encode(input)?;
            trace.record(&format!("encoded_{name}"), &latent, false, self.cancel)?;
            progress.items_done += 1;
            progress.measure(started.elapsed());
            notify(&progress);
            Ok(latent.f_to_kind(Kind::BFloat16)?)
        };
        // The first, unused sample advances the global posterior RNG.
        drop(encode("discard", &inputs.source.f_repeat([1, 1, 3, 2])?)?);
        let source = encode("source", &inputs.source)?;
        let mask = encode("mask", &inputs.mask)?;
        let position = encode("position", &inputs.position)?;
        let normal = encode("normal", &inputs.normal)?;
        let material = encode("pbr", &inputs.material()?)?;
        let zeros = source.f_zeros_like()?;
        let condition = Tensor::f_cat(&[&source, &zeros, &zeros, &mask], 1)?;
        // The initial diffusion noise uses its own freshly seeded generator.
        // Reset only after the final posterior draw.
        Cuda::manual_seed(u64::from(request.seed));
        let noise = Tensor::f_randn([1, 32, 192, 128], (Kind::BFloat16, Device::Cuda(0)))?;
        let model_input =
            Tensor::f_cat(&[noise.f_narrow(1, 0, 16)?, material, position, normal], 1)?;
        trace.record("model_input", &model_input, true, self.cancel)?;
        trace.record("image_condition", &condition, true, self.cancel)?;
        Ok(())
    }

    pub(super) fn colors(
        &self,
        request: &TextureRequest<'_>,
        trace: &mut Trace<'_>,
        notify: &mut impl FnMut(&Progress),
    ) -> Result<()> {
        self.pass
            .before("Kandinsky3D texture decode", self.cancel)?;
        let started = Instant::now();
        let (_, state) = TensorInfo::read(
            request.input,
            "maps_step20",
            &[1, 32, 192, 128],
            32 * 192 * 128,
            self.cancel,
        )?;
        let state = state
            .f_to_kind(Kind::BFloat16)?
            .f_to_device(Device::Cuda(0))?;
        let mut report = Progress {
            phase: "Kandinsky3D texture sheets".into(),
            items_total: Some(2),
            eta_basis: EtaBasis::Items,
            ..Progress::default()
        };
        notify(&report);
        for (name, offset) in [("albedo", 0), ("material", 16)] {
            self.pass.trim(self.cancel)?;
            let decoded = self.decode(&state.f_narrow(1, offset, 16)?)?;
            trace.record(name, &decoded, true, self.cancel)?;
            report.items_done += 1;
            report.measure(started.elapsed());
            notify(&report);
        }
        Ok(())
    }
}
