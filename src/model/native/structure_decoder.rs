use super::StructureLatent;
use super::StructureReport;
use super::StructureVolume;
use super::Weights;
use super::cuda_pass::CudaPass;
use super::structure_volume::occupancy;
use crate::model::Precision;
use crate::model::Role;
use crate::sdk::Client;
use crate::sdk::EtaBasis;
use crate::sdk::NativeStage;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use sha2::Digest;
use sha2::Sha256;
use std::fmt;
use std::fs::File;
use std::sync::Arc;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use tch::no_grad;
use teamy_cancellation::CancellationScope;

/// Native dense portion of the TRELLIS.2 shape VAE. Loads only the 74 structure
/// tensors while checking the digest of the complete local shape file.
pub struct StructureDecoder {
    weights: Weights,
    _lease: Arc<File>,
}
impl fmt::Debug for StructureDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructureDecoder")
            .field("weights", &self.weights.report)
            .finish_non_exhaustive()
    }
}
impl StructureDecoder {
    /// # Errors
    /// Fails for an unavailable profile slot, a failed checkpoint verification or cancellation.
    pub fn load(
        client: &Client,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        Self::load_resident(client, Arc::new(client.model_lease()?), observe, cancel)
    }

    pub(in crate::model::native) fn load_resident(
        client: &Client,
        lease: Arc<File>,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        Self::load_on(client, lease, observe, None, cancel)
    }
    fn load_on(
        client: &Client,
        lease: Arc<File>,
        observe: impl FnMut(&Progress),
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let weights = Weights::load_on(
            &client.configuration()?,
            Role::Shape,
            "struct_dec.",
            observe,
            pass,
            cancel,
        )?;
        ensure!(
            weights.len() == 74,
            "Expected 74 tensors in the structure decoder"
        );
        Ok(Self {
            weights,
            _lease: lease,
        })
    }

    /// Evaluate the f32 convolutions in a private CUDA pass. The mask still
    /// uses the CPU's exact sign threshold and pooling order.
    ///
    /// # Errors
    /// Requires the guarded CUDA environment, a free profile and uninterrupted
    /// admission. Device memory and the model lease are released before return.
    pub fn run_cuda_once(
        client: &Client,
        latent: &StructureLatent,
        side: u32,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<StructureVolume> {
        Self::run_cuda_precision(client, latent, side, Precision::F32, observe, cancel)
    }

    /// Evaluate a single guarded dense pass with explicit computation precision.
    /// Both paths return float32 logits and apply the same strict sign test on CPU.
    ///
    /// # Errors
    /// Requires a fresh admitted device, checked local weights, a supported side,
    /// an idle profile and a live cancellation scope.
    pub fn run_cuda_precision(
        client: &Client,
        latent: &StructureLatent,
        side: u32,
        precision: Precision,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<StructureVolume> {
        cancel.bail_if_cancelled()?;
        Self::run_cuda_owned(
            client,
            latent,
            side,
            precision,
            Arc::new(client.model_lease()?),
            observe,
            cancel,
        )
    }

    pub(super) fn run_cuda_owned(
        client: &Client,
        latent: &StructureLatent,
        side: u32,
        precision: Precision,
        lease: Arc<File>,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<StructureVolume> {
        cancel.bail_if_cancelled()?;
        ensure!(matches!(side, 32 | 64), "Choose a 32 or 64 voxel side");
        let mut pass = CudaPass::start(client, NativeStage::DecodeStructure, cancel)?;
        pass.before("structure decoder parameter read", cancel)?;
        let mut decoder = Self::load_on(
            client,
            Arc::clone(&lease),
            &mut observe,
            Some(&pass),
            cancel,
        )?;
        pass.before("structure decoder device transfer", cancel)?;
        decoder.weights.move_to_cuda(&mut pass, cancel)?;
        pass.before("structure decoder evaluation", cancel)?;
        let mut result =
            decoder.decode_on(latent, side, precision, observe, Some(&pass), cancel)?;
        drop(decoder);
        result.report.gpu_stage = Some(pass.finish("DecodeStructure".to_owned(), cancel)?);
        drop(lease);
        Ok(result)
    }

    /// # Errors
    /// Accepts 32 or 64 for the occupancy side. Propagates tensor errors and cancellation.
    pub fn decode(
        &self,
        latent: &StructureLatent,
        side: u32,
        precision: Precision,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<StructureVolume> {
        self.decode_on(latent, side, precision, observe, None, cancel)
    }

    fn decode_on(
        &self,
        latent: &StructureLatent,
        side: u32,
        precision: Precision,
        mut observe: impl FnMut(&Progress),
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<StructureVolume> {
        ensure!(matches!(side, 32 | 64), "Choose a 32 or 64 voxel side");
        let start = Instant::now();
        let mut progress = Progress {
            phase: "structure · decoding".into(),
            items_total: Some(12),
            eta_basis: EtaBasis::Unavailable,
            ..Progress::default()
        };
        observe(&progress);
        let mut step = |stage: &str| -> Result<()> {
            cancel.bail_if_cancelled()?;
            if let Some(gpu) = pass {
                gpu.block(cancel)?;
            }
            progress.items_done += 1;
            progress.phase = format!("structure · {stage}");
            progress.measure(start.elapsed());
            observe(&progress);
            Ok(())
        };
        let output = no_grad(|| -> Result<Tensor> {
            cancel.bail_if_cancelled()?;
            // StructureLatent enforces exactly eight contiguous 16³ float32 channels.
            let input = Tensor::f_from_data_size(latent.bytes(), &[1, 8, 16, 16, 16], Kind::Float)?
                .f_to_kind(precision.kind())?
                .f_to_device(self.weights.get("input_layer.weight")?.device())?;
            let mut state = self.conv(&input, "input_layer", pass, cancel)?;
            step("input projection")?;
            for index in 0..2 {
                let name = format!("middle_block.{index}");
                state = self.residual(&state, &name, pass, cancel)?;
                step(&name)?;
            }
            for index in 0..8 {
                let name = format!("blocks.{index}");
                state = if matches!(index, 2 | 5) {
                    shuffle(&self.conv(&state, &format!("{name}.conv"), pass, cancel)?)?
                } else {
                    self.residual(&state, &name, pass, cancel)?
                };
                step(&name)?;
            }
            let activated = self.activate(&state, "out_layer.0")?;
            let result = self.conv(&activated, "out_layer.2", pass, cancel)?;
            Ok(result
                .f_to_kind(Kind::Float)?
                .f_contiguous()?
                .f_to_device(Device::Cpu)?)
        })?;
        ensure!(
            output.size() == [1, 1, 64, 64, 64],
            "Unexpected decoded structure dimensions"
        );
        let mut logits = vec![0; output.numel() * 4];
        output.f_copy_data_u8(&mut logits, output.numel())?;
        let occupancy = occupancy(&logits, usize::try_from(side)?, cancel)?;
        let occupied = occupancy.iter().copied().map(u32::from).sum();
        step("occupancy")?;
        let report = StructureReport {
            gpu_stage: None,
            weights: self.weights.report.clone(),
            precision,
            latent_sha256: format!("{:x}", Sha256::digest(latent.bytes())),
            logits_sha256: format!("{:x}", Sha256::digest(&logits)),
            occupancy_sha256: format!("{:x}", Sha256::digest(&occupancy)),
            side,
            occupied,
            cells: side.pow(3),
            progress,
            logits_path: None,
            occupancy_path: None,
            comparison: None,
            differing_cells: None,
        };
        Ok(StructureVolume {
            report,
            logits,
            occupancy,
        })
    }
    fn residual(
        &self,
        input: &Tensor,
        name: &str,
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let a = self.activate(input, &format!("{name}.norm1"))?;
        let first = self.conv(&a, &format!("{name}.conv1"), pass, cancel)?;
        cancel.bail_if_cancelled()?;
        let b = self.activate(&first, &format!("{name}.norm2"))?;
        let second = self.conv(&b, &format!("{name}.conv2"), pass, cancel)?;
        Ok(input.f_add(&second)?)
    }
    fn activate(&self, input: &Tensor, name: &str) -> Result<Tensor> {
        let kind = input.f_kind()?;
        let weight = self
            .weights
            .get(&format!("{name}.weight"))?
            .f_to_kind(kind)?;
        let bias = self.weights.get(&format!("{name}.bias"))?.f_to_kind(kind)?;
        let channels = input.size5()?.1;
        Ok(input
            .f_permute([0, 2, 3, 4, 1])?
            .f_contiguous()?
            .f_layer_norm([channels], Some(&weight), Some(&bias), 1e-5, false)?
            .f_permute([0, 4, 1, 2, 3])?
            .f_contiguous()?
            .f_silu()?)
    }
    fn conv(
        &self,
        input: &Tensor,
        name: &str,
        pass: Option<&CudaPass>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        let kind = input.f_kind()?;
        let weight = self
            .weights
            .get(&format!("{name}.weight"))?
            .f_to_kind(kind)?;
        let bias = self.weights.get(&format!("{name}.bias"))?.f_to_kind(kind)?;
        conv3d(input, &weight, &bias, pass, cancel)
    }
}

/// Process two depth planes at a time with a one-plane halo on both sides.
/// This bounds the temporary convolution matrix and gives every slab a cancellation point.
fn conv3d(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    pass: Option<&CudaPass>,
    cancel: &CancellationScope,
) -> Result<Tensor> {
    let (outputs, inputs, x, y, z) = weight.size5()?;
    ensure!(
        [x, y, z] == [3, 3, 3] && input.size5()?.1 == inputs && bias.size1()? == outputs,
        "Unexpected structure convolution shape"
    );
    let depth = input.size5()?.2;
    let padded = input.f_constant_pad_nd([0, 0, 0, 0, 1, 1])?;
    let mut slabs = Vec::new();
    for start in (0..depth).step_by(2) {
        CudaPass::tile(pass, start / 2, cancel)?;
        let slice = padded.f_narrow(2, start, (depth - start).min(2) + 2)?;
        slabs.push(slice.f_conv3d(weight, Some(bias), [1; 3], [0, 1, 1], [1; 3], 1)?);
    }
    Ok(Tensor::f_cat(&slabs, 2)?)
}

fn shuffle(input: &Tensor) -> Result<Tensor> {
    let (batch, channels, x, y, z) = input.size5()?;
    ensure!(
        channels % 8 == 0,
        "Structure upsampling requires eight subcells per channel"
    );
    Ok(input
        .f_reshape([batch, channels / 8, 2, 2, 2, x, y, z])?
        .f_permute([0, 1, 5, 2, 6, 3, 7, 4])?
        .f_reshape([batch, channels / 8, x * 2, y * 2, z * 2])?)
}

#[cfg(test)]
mod tests {
    use super::conv3d;
    use super::shuffle;
    use eyre::Result;
    use tch::Device;
    use tch::Kind;
    use tch::Tensor;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn tiled_convolution_matches_full_grid_with_odd_depth() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let options = (Kind::Float, Device::Cpu);
            let input = Tensor::f_arange(120, options)?.f_reshape([1, 2, 5, 3, 4])?;
            let weight = Tensor::f_arange(162, options)?.f_reshape([3, 2, 3, 3, 3])?;
            let bias = Tensor::f_arange(3, options)?;
            let reference = input.f_conv3d(&weight, Some(&bias), [1; 3], [1; 3], [1; 3], 1)?;
            let actual = conv3d(&input, &weight, &bias, None, &scope)?;
            assert!(actual.f_equal(&reference)?);
            Ok(())
        })
    }
    #[test]
    fn subcell_order_preserves_channels_and_axes() -> Result<()> {
        let input =
            Tensor::f_arange(32, (Kind::Int64, Device::Cpu))?.f_reshape([1, 16, 1, 1, 2])?;
        let grid = shuffle(&input)?;
        assert_eq!(grid.size(), [1, 2, 2, 2, 4]);
        let mut values = [0_i64; 32];
        grid.f_copy_data(&mut values, 32)?;
        assert_eq!(
            values[..16],
            [0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15]
        );
        assert_eq!(values[17], 18);
        Ok(())
    }
}
