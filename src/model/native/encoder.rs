use super::Features;
use super::TokenReport;
use super::Weights;
use super::attention::attend;
use super::comparison::values;
use super::cuda_pass::CudaPass;
use super::probe::Probe;
use super::rope::Rope;
use crate::conditioning::Prepared;
use crate::model::Attention;
use crate::model::DinoEvaluation;
use crate::model::DinoStorage;
use crate::model::Role;
use crate::model::WeightReport;
use crate::sdk::Client;
use crate::sdk::GpuStageMemory;
use crate::sdk::NativeStage;
use crate::sdk::Progress;
use eyre::Result;
use eyre::WrapErr;
use eyre::ensure;
use sha2::Digest;
use sha2::Sha256;
use std::fmt;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use tch::no_grad;
use teamy_cancellation::CancellationScope;

const DEPTH: u64 = 24;
const EPSILON: f64 = 1e-5;
const CHANNELS: i64 = 1024;
const PATCH: u32 = 16;
const HEADS: i64 = 16;
const WIDTH: i64 = 64;

/// Persistent native `DINOv3` ViT-L/16. A single instance handles both token grids
/// and successive inputs. Drop releases the profile's model slot.
pub struct Encoder {
    weights: Weights,
    storage: DinoStorage,
    evaluation: Option<DinoEvaluation>,
    _lease: Arc<File>,
}
impl fmt::Debug for Encoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Encoder")
            .field("weights", &self.weights.report)
            .field("storage", &self.storage)
            .field("evaluation", &self.evaluation)
            .finish_non_exhaustive()
    }
}
impl Encoder {
    /// # Errors
    /// Rejects concurrent model ownership, unavailable or unverified files and cancellation.
    pub fn load(
        client: &Client,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        Self::load_with_storage(client, DinoStorage::default(), observe, cancel)
    }
    /// # Errors
    /// As for load, including tensor conversion and cancellation while matching parameter storage.
    pub fn load_with_storage(
        client: &Client,
        storage: DinoStorage,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        Self::load_resident(
            client,
            Arc::new(client.model_lease()?),
            storage,
            observe,
            cancel,
        )
    }

    pub(in crate::model::native) fn load_resident(
        client: &Client,
        lease: Arc<File>,
        storage: DinoStorage,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        Self::load_on(client, lease, storage, observe, None, cancel)
    }

    fn load_on(
        client: &Client,
        lease: Arc<File>,
        storage: DinoStorage,
        observe: impl FnMut(&Progress),
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut weights = Weights::load_on(
            &client.configuration()?,
            Role::Dino,
            "",
            observe,
            pass,
            cancel,
        )?;
        if storage == DinoStorage::F16 {
            weights.round_encoder(cancel)?;
        }
        Ok(Self {
            weights,
            storage,
            evaluation: None,
            _lease: lease,
        })
    }

    /// Encode one or both grids in a single, separately admitted CUDA pass.
    /// Image preparation, rotary phases, output digests and comparisons stay on CPU.
    /// The device never owns a second model, even when both grids are requested.
    ///
    /// # Errors
    /// Requires a free profile, the guarded CUDA environment, pinned parameters,
    /// one or two prepared inputs and uninterrupted device admission.
    pub fn run_cuda_once(
        client: &Client,
        inputs: &[Prepared],
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<(WeightReport, Vec<Features>, GpuStageMemory)> {
        cancel.bail_if_cancelled()?;
        Self::run_cuda_owned(
            client,
            inputs,
            Arc::new(client.model_lease()?),
            None,
            observe,
            cancel,
        )
    }

    pub(super) fn run_cuda_owned(
        client: &Client,
        inputs: &[Prepared],
        lease: Arc<File>,
        evaluation: Option<DinoEvaluation>,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<(WeightReport, Vec<Features>, GpuStageMemory)> {
        cancel.bail_if_cancelled()?;
        ensure!(
            (1..=2).contains(&inputs.len()),
            "Choose one or both DINOv3 grids"
        );
        let mut pass = CudaPass::start(client, NativeStage::Dino, cancel)?;
        pass.before("DINOv3 parameter read", cancel)?;
        let mut encoder = Self::load_on(
            client,
            Arc::clone(&lease),
            DinoStorage::F16,
            &mut observe,
            Some(&pass),
            cancel,
        )?;
        pass.before("DINOv3 device transfer", cancel)?;
        encoder.weights.move_to_cuda(&mut pass, cancel)?;
        encoder.evaluation = evaluation;
        let mut results = Vec::with_capacity(inputs.len());
        for input in inputs {
            pass.before("DINOv3 conditioning", cancel)?;
            results.push(encoder.encode_on(
                input,
                Attention::Sdpa,
                None,
                &mut observe,
                Some(&pass),
                cancel,
            )?);
        }
        let report = encoder.weights().clone();
        drop(encoder);
        let memory = pass.finish("Dino".to_owned(), cancel)?;
        drop(lease);
        Ok((report, results, memory))
    }

    #[must_use]
    pub const fn weights(&self) -> &WeightReport {
        &self.weights.report
    }

    /// # Errors
    /// Requires a matching 512 or 1024 preparation. Returns CPU math errors or cancellation
    /// between blocks, projections, attention tiles and output chunks.
    pub fn encode(
        &self,
        input: &Prepared,
        mode: Attention,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Features> {
        self.encode_with_trace(input, mode, None, observe, cancel)
    }

    /// Optionally record one sample in every 257 activated float values to diagnose
    /// numeric differences. Parameters are never traced.
    /// # Errors
    /// As for encode, including errors creating the optional trace without overwrite.
    pub fn encode_with_trace(
        &self,
        input: &Prepared,
        mode: Attention,
        trace: Option<&Path>,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Features> {
        self.encode_on(input, mode, trace, observe, None, cancel)
    }

    fn encode_on(
        &self,
        input: &Prepared,
        mode: Attention,
        trace: Option<&Path>,
        mut observe: impl FnMut(&Progress),
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<Features> {
        let mut probe = Probe::new(trace)?;
        let side = input.report.resolution;
        ensure!(
            matches!(side, 512 | 1024) && input.pixels.dimensions() == (side, side),
            "Invalid encoder image dimensions"
        );
        ensure!(
            format!("{:x}", Sha256::digest(input.pixels.as_raw())) == input.report.pixel_sha256,
            "Prepared pixels changed since preprocessing"
        );
        let start = Instant::now();
        let mut progress = Progress {
            phase: format!("DINOv3 {side} · transformer"),
            items_total: Some(DEPTH),
            ..Progress::default()
        };
        observe(&progress);
        let grid = side / PATCH;
        let output = no_grad(|| -> Result<Tensor> {
            cancel.bail_if_cancelled()?;
            let mut x = self.embed(input, &mut probe)?;
            probe.capture("embeddings", &x)?;
            let rope = if self.evaluation.is_some_and(DinoEvaluation::phase) {
                let frequency_device = if self.evaluation == Some(DinoEvaluation::Frequency) {
                    x.device()
                } else {
                    Device::Cpu
                };
                Rope::build(grid, x.device(), frequency_device)?
            } else {
                Rope::new(grid)?.on_device(x.device())?
            };
            for block in 0..DEPTH {
                cancel.bail_if_cancelled()?;
                x = self
                    .block(&x, &rope, mode, block, &mut probe, cancel)
                    .wrap_err_with(|| format!("DINOv3 block {block}"))?;
                if let Some(gpu) = pass {
                    gpu.block(cancel)?;
                }
                if matches!(block, 0 | 1 | 5 | 11 | 17 | 23) {
                    probe.capture(&format!("layer.{block}"), &x)?;
                }
                progress.items_done = block + 1;
                progress.measure(start.elapsed());
                observe(&progress);
            }
            cancel.bail_if_cancelled()?;
            // TRELLIS requests the full sequence with skip_norm_elementwise enabled.
            Ok(
                x.f_layer_norm::<&Tensor>([CHANNELS], None, None, EPSILON, false)?
                    .f_contiguous()?
                    .f_to_device(Device::Cpu)?,
            )
        })?;
        let shape = [1, grid * grid + 5, 1024];
        ensure!(
            output.size() == shape.map(i64::from) && output.f_kind()? == Kind::Float,
            "Unexpected native output schema"
        );
        probe.capture("output", &output)?;
        probe.save(cancel)?;
        let count = output.numel();
        let mut bytes = vec![0; count * 4];
        output.f_copy_data_u8(&mut bytes, count)?;
        let (mut sum, mut squares) = (0.0, 0.0);
        for (i, x) in values(&bytes).enumerate() {
            if i.is_multiple_of(65_536) {
                cancel.bail_if_cancelled()?;
            }
            ensure!(x.is_finite(), "Non-finite DINOv3 token at element {i}");
            sum += x;
            squares += x * x;
        }
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let n = f64::from(u32::try_from(count)?);
        progress.phase = format!("DINOv3 {side} · encoded");
        progress.measure(start.elapsed());
        observe(&progress);
        let report = TokenReport {
            preparation: input.report.clone(),
            attention: mode,
            storage: self.storage,
            evaluation: self.evaluation,
            shape,
            bytes: u64::try_from(bytes.len())?,
            sha256: digest,
            mean: sum / n,
            root_mean_square: (squares / n).sqrt(),
            progress,
            output: None,
            comparison: None,
        };
        Ok(Features { report, bytes })
    }

    fn embed(&self, input: &Prepared, probe: &mut Probe) -> Result<Tensor> {
        let n = i64::from(input.report.resolution);
        let rgb = Tensor::f_from_slice(input.pixels.as_raw())?
            .f_reshape([1, n, n, 3])?
            .f_to_kind(Kind::Float)?
            .f_div_scalar(255.0)?;
        let w = &self.weights;
        let kernel = w.get("embeddings.patch_embeddings.weight")?;
        let device = if self.evaluation.is_some_and(DinoEvaluation::normalize) {
            kernel.device()
        } else {
            Device::Cpu
        };
        let mean = Tensor::f_from_slice(&[0.485_f32, 0.456, 0.406])?.f_to_device(device)?;
        let std = Tensor::f_from_slice(&[0.229_f32, 0.224, 0.225])?.f_to_device(device)?;
        let pixels = rgb
            .f_to_device(device)?
            .f_sub(&mean)?
            .f_div(&std)?
            .f_permute([0, 3, 1, 2])?;
        let pixels = if self.evaluation == Some(DinoEvaluation::ChannelsLast) {
            pixels
        } else {
            pixels.f_contiguous()?
        };
        probe.capture("normalized", &pixels)?;
        let patches = pixels
            .f_to_device(kernel.device())?
            .f_conv2d(
                kernel,
                Some(w.get("embeddings.patch_embeddings.bias")?),
                [16, 16],
                [0, 0],
                [1, 1],
                1,
            )?
            .f_flatten(2, -1)?
            .f_transpose(1, 2)?;
        Ok(Tensor::f_cat(
            &[
                w.get("embeddings.cls_token")?,
                w.get("embeddings.register_tokens")?,
                &patches,
            ],
            1,
        )?)
    }

    fn block(
        &self,
        x: &Tensor,
        rope: &Rope,
        mode: Attention,
        block: u64,
        probe: &mut Probe,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let w = &self.weights;
        let key = format!("layer.{block}");
        let normalize = |x: &Tensor, n: usize| -> Result<Tensor> {
            let weight = w.get(&format!("{key}.norm{n}.weight"))?;
            let bias = w.get(&format!("{key}.norm{n}.bias"))?;
            Ok(x.f_layer_norm([CHANNELS], Some(weight), Some(bias), EPSILON, false)?)
        };
        let norm = normalize(x, 1)?;
        if block == 0 {
            probe.capture("layer.0.norm1", &norm)?;
        }
        let mut proj = |name: &str| -> Result<Tensor> {
            cancel.bail_if_cancelled()?;
            let p = w.linear(&norm, &format!("{key}.attention.{name}_proj"), name != "k")?;
            if block == 0 {
                probe.capture(&format!("{key}.attention.{name}_proj"), &p)?;
            }
            Ok(p.f_reshape([1, -1, HEADS, WIDTH])?.f_transpose(1, 2)?)
        };
        let queries = rope.apply(&proj("q")?)?;
        let keys = rope.apply(&proj("k")?)?;
        let values = proj("v")?;
        let attention = attend(mode, &queries, &keys, &values, cancel)?
            .f_transpose(1, 2)?
            .f_reshape([1, -1, CHANNELS])?;
        cancel.bail_if_cancelled()?;
        let projected = w.linear(&attention, &format!("{key}.attention.o_proj"), true)?;
        if block == 0 {
            probe.capture("layer.0.attention.o_proj", &projected)?;
        }
        let residual =
            x.f_add(&projected.f_mul(w.get(&format!("{key}.layer_scale1.lambda1"))?)?)?;
        cancel.bail_if_cancelled()?;
        let norm2 = normalize(&residual, 2)?;
        if block == 0 {
            probe.capture("layer.0.norm2", &norm2)?;
        }
        let up = w
            .linear(&norm2, &format!("{key}.mlp.up_proj"), true)?
            .f_gelu("none")?;
        cancel.bail_if_cancelled()?;
        let down = w.linear(&up, &format!("{key}.mlp.down_proj"), true)?;
        if block == 0 {
            probe.capture("layer.0.mlp.down_proj", &down)?;
        }
        Ok(residual.f_add(&down.f_mul(w.get(&format!("{key}.layer_scale2.lambda1"))?)?)?)
    }
}
