use super::super::cuda_pass::CudaPass;
use super::super::require_cpu;
use super::super::rope::Rope;
use super::EncodeReport;
use super::EncodeRequest;
use super::parameters::Parameters;
use super::trace::Trace;
use crate::asset::SourceImage;
use crate::model::kandinsky::Canvas;
use crate::model::kandinsky::Component;
use crate::model::kandinsky::Conditioning;
use crate::model::kandinsky::Inputs;
use crate::sdk::Client;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::mem;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// ViT-H+/16. The reference keeps FP32 parameters and residual streams.
/// Its CUDA autocast policy applies BF16 to conv, projections and SDPA.
struct Dino<'a> {
    weights: Parameters,
    pass: Option<&'a CudaPass>,
    kind: Kind,
    device: Device,
    attention: Vec<String>,
}

impl Dino<'_> {
    fn pixels(&self, canvas: &Canvas, side: i64) -> Result<Tensor> {
        let image = Tensor::f_from_slice(canvas.rgba.as_flattened())?
            .f_reshape([1, 1024, 1024, 4])?
            .f_to_device(self.device)?
            .f_to_kind(Kind::Half)?
            .f_permute([0, 3, 1, 2])?
            .f_to_kind(Kind::Float)?
            .f_upsample_bilinear2d([side, side], false, None, None)?;
        let gray = image
            .f_select(1, 0)?
            .f_mul_scalar(0.299)?
            .f_add(&image.f_select(1, 1)?.f_mul_scalar(0.587)?)?
            .f_add(&image.f_select(1, 2)?.f_mul_scalar(0.114)?)?;
        let rgb = Tensor::f_stack(&[&gray, &gray, &gray], 1)?;
        let channel = |v: [f32; 3]| {
            Tensor::f_from_slice(&v)?
                .f_reshape([1, 3, 1, 1])?
                .f_to_device(self.device)
        };
        Ok(rgb
            .f_sub(&channel([0.485, 0.456, 0.406])?)?
            .f_div(&channel([0.229, 0.224, 0.225])?)?)
    }

    fn embeddings(&self, pixels: &Tensor) -> Result<Tensor> {
        let get = |key: &str| self.weights.get(key);
        let patch = get("embeddings.patch_embeddings.weight")?.f_to_kind(self.kind)?;
        let bias = get("embeddings.patch_embeddings.bias")?.f_to_kind(self.kind)?;
        let projected = pixels
            .f_to_kind(self.kind)?
            .f_conv2d(&patch, Some(&bias), [16, 16], [0, 0], [1, 1], 1)?
            .f_flatten(2, -1)?
            .f_transpose(1, 2)?
            .f_to_kind(Kind::Float)?;
        Ok(Tensor::f_cat(
            &[
                get("embeddings.cls_token")?,
                get("embeddings.register_tokens")?,
                &projected,
            ],
            1,
        )?)
    }
    fn block(
        &mut self,
        x: &Tensor,
        rotary: &Rope,
        layer: u64,
        capture: &mut impl FnMut(&str, &Tensor, bool) -> Result<()>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        let w = &self.weights;
        let root = format!("layer.{layer}");
        let norm = w.norm(x, &format!("{root}.norm1"), 1280, 1e-5)?;
        let head = |projection: &str, bias: bool| -> Result<Tensor> {
            let value = w
                .linear(
                    &norm,
                    &format!("{root}.attention.{projection}_proj"),
                    bias,
                    self.kind,
                )?
                .f_reshape([1, -1, 20, 64])?
                .f_transpose(1, 2)?;
            if projection == "v" {
                Ok(value)
            } else {
                Ok(rotary.apply(&value)?.f_to_kind(self.kind)?)
            }
        };
        let query = head("q", true)?;
        let key = head("k", false)?;
        let value = head("v", true)?;
        if layer == 0 {
            let which = Tensor::f_internal_fused_sdp_choice::<&Tensor>(
                &query, &key, &value, None, 0., false, None, false,
            )?;
            self.attention.push(match which {
                0 => "math".into(),
                1 => "flash".into(),
                2 => "efficient".into(),
                3 => "cudnn".into(),
                n => format!("sdpa-{n}"),
            });
            capture("q", &query, false)?;
            capture("k", &key, false)?;
            capture("v", &value, false)?;
        }
        let attended = Tensor::f_scaled_dot_product_attention::<&Tensor>(
            &query, &key, &value, None, 0., false, None, false,
        )?;
        if layer == 0 {
            capture("attention", &attended, false)?;
        }
        let attended = attended
            .f_transpose(1, 2)?
            .f_contiguous()?
            .f_reshape([1, -1, 1280])?;
        let update = w.linear(
            &attended,
            &format!("{root}.attention.o_proj"),
            true,
            self.kind,
        )?;
        let x = update
            .f_mul(w.get(&format!("{root}.layer_scale1.lambda1"))?)?
            .f_add(x)?;
        cancel.bail_if_cancelled()?;
        let norm = w.norm(&x, &format!("{root}.norm2"), 1280, 1e-5)?;
        let layer =
            |v: &Tensor, key: &str| w.linear(v, &format!("{root}.mlp.{key}_proj"), true, self.kind);
        let gated = layer(&norm, "gate")?
            .f_silu()?
            .f_mul(&layer(&norm, "up")?)?;
        Ok(layer(&gated, "down")?
            .f_mul(w.get(&format!("{root}.layer_scale2.lambda1"))?)?
            .f_add(&x)?)
    }

    fn positions(&self, pixels: u16, ids: &Tensor) -> Result<Tensor> {
        let side = i64::from(pixels) / 16;
        let options = (Kind::Float, self.device);
        let axis = Tensor::f_arange(side, options)?.f_add_scalar(0.5)?;
        let row = axis.f_unsqueeze(1)?.f_repeat([1, side])?;
        let col = axis.f_unsqueeze(0)?.f_repeat([side, 1])?;
        let coords = Tensor::f_stack(&[row, col], -1)?
            .f_reshape([-1, 2])?
            .f_div_scalar(side)?
            .f_mul_scalar(2.)?
            .f_sub_scalar(1.)?;
        Ok(
            Tensor::f_cat(&[Tensor::f_zeros([5, 2], options)?, coords], 0)?
                .f_index_select(0, ids)?,
        )
    }
    fn forward(
        &mut self,
        canvas: &Canvas,
        condition: &Conditioning,
        trace: &mut Trace<'_>,
        notify: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<()> {
        let name = if condition.size == 1024 {
            "detail"
        } else {
            "coarse"
        };
        if let Some(pass) = self.pass {
            pass.before(name, cancel)?;
        }
        let start = Instant::now();
        let mut progress = Progress {
            phase: format!("Kandinsky3D {name} ViT-H+ blocks"),
            items_total: Some(32),
            eta_basis: EtaBasis::Items,
            ..Progress::default()
        };
        notify(&progress);
        let mut capture = |key: &str, t: &Tensor, output: bool| {
            trace.record(&format!("{name}_{key}"), t, output, cancel)
        };
        let pixels = self.pixels(canvas, i64::from(condition.size))?;
        capture("pixels", &pixels, false)?;
        let mut x = self.embeddings(&pixels)?;
        capture("embed", &x, false)?;
        let rotary = Rope::kandinsky(u32::from(condition.size) / 16, self.device)?;
        for i in 0..32 {
            x = self.block(&x, &rotary, i, &mut capture, cancel)?;
            if let Some(pass) = self.pass {
                pass.block(cancel)?;
            }
            if i == 0 {
                capture("block0", &x, false)?;
            }
            progress.items_done = i + 1;
            progress.measure(start.elapsed());
            notify(&progress);
        }
        capture("last", &x, false)?;
        let features = x
            .f_layer_norm::<&Tensor>([1280], None, None, 1e-6, false)?
            .f_select(0, 0)?;
        let indices = condition
            .indices
            .iter()
            .copied()
            .map(i64::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let ids = Tensor::f_from_slice(&indices)?.f_to_device(self.device)?;
        let selected = features.f_index_select(0, &ids)?;
        let positions = self.positions(condition.size, &ids)?;
        let cls = self.weights.norm(&x, "norm", 1280, 1e-5)?.f_select(1, 0)?;
        capture("features", &selected, true)?;
        capture("positions", &positions, true)?;
        capture("cls", &cls, true)?;
        if let Some(pass) = self.pass {
            pass.block(cancel)?;
        }
        Ok(())
    }
}

/// Run both pinned ViT-H+ conditioning passes. CPU uses FP32. CUDA requires
/// explicit selection, one board, the shared lease and a verified hard limit.
/// # Errors
/// Invalid inputs, a busy device, missing assets, cancellation or malformed
/// comparison tensors stop the pass. An output directory is never reused.
pub fn encode(
    client: &Client,
    request: &EncodeRequest<'_>,
    notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<EncodeReport> {
    encode_checked(client, request, None, notify, cancel)
}

pub(crate) fn encode_checked(
    client: &Client,
    request: &EncodeRequest<'_>,
    staged: Option<Vec<u8>>,
    mut notify: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<EncodeReport> {
    let start = Instant::now();
    if !request.cuda {
        require_cpu()?;
    }
    ensure!(
        !request.trace || request.output.is_some(),
        "--trace needs --output"
    );
    let inputs = {
        let image = if let Some(bytes) = staged {
            SourceImage::decode(bytes, cancel)?
        } else {
            SourceImage::open(request.image, cancel)?
        };
        Inputs::prepare(&image, cancel)?
    };
    let mut trace = Trace::open(request.output, request.compare, request.trace)?;
    let _lease = client.model_lease()?;
    let _inference = tch::no_grad_guard();
    tch::set_num_threads(1);
    // Read and authenticate on CPU before reserving the accelerator.
    let host = Parameters::load(
        &client.configuration()?,
        Component::Encoder,
        "model.safetensors",
        cancel,
        &mut notify,
    )?;
    let pass = request
        .cuda
        .then(|| CudaPass::start_kandinsky(client, Component::Encoder, cancel))
        .transpose()?;
    // Drop partially transferred tensors before returning this pass's cache,
    // including when a cancellation interrupts the first transfer.
    let mut weights = host;
    let (device, kind, precision) = if let Some(gpu) = &pass {
        weights.place(gpu, cancel)?;
        (Device::Cuda(0), Kind::BFloat16, "cuda-f32-bf16")
    } else {
        (Device::Cpu, Kind::Float, "cpu-f32")
    };
    let mut network = Dino {
        attention: Vec::new(),
        weights,
        pass: pass.as_ref(),
        device,
        kind,
    };
    for condition in [&inputs.detail, &inputs.coarse] {
        network.forward(&inputs.canvas, condition, &mut trace, &mut notify, cancel)?;
    }
    let attention = mem::take(&mut network.attention);
    drop(network);
    let gpu = pass
        .as_ref()
        .map(|p| p.finish("Kandinsky3D ViT-H+".into(), cancel))
        .transpose()?;
    Ok(EncodeReport {
        inputs: inputs.report,
        precision: precision.into(),
        attention,
        elapsed_ms: u64::try_from(start.elapsed().as_millis())?,
        tensors: trace.rows,
        gpu,
    })
}
