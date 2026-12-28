use super::Flow;
use super::SampleReport;
use super::SampleRequest;
use super::Sampling;
use super::cuda_mailbox::CudaMailbox;
use super::operator_probe::OperatorProbe;
use crate::model::Precision;
use crate::model::Stage;
use crate::model::StructureEvaluation;
use crate::reference::GpuLease;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::GpuStageMemory;
use crate::sdk::NativeStage;
use crate::sdk::Progress;
use crate::sdk::Settings;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use std::cell::RefCell;
use std::env;
use std::path::Path;
use std::sync::Arc;
use tch::Device;
use teamy_cancellation::CancellationScope;

unsafe extern "C" {
    fn mesh_accelerator(operation: i32, stats: *mut i64, ceiling_mib: u32) -> i32;
}

/// The pinned ABI has no accelerator memory-statistics wrapper in tch 0.24.
fn accelerator(operation: i32) -> Result<[u64; 4]> {
    accelerator_with_limit(operation, 0)
}

fn accelerator_with_limit(operation: i32, ceiling_mib: u32) -> Result<[u64; 4]> {
    let mut values = [0_i64; 4];
    // SAFETY: The C shim has a no-throw ABI, writes at most four aligned
    // int64_t counters, and retains no pointer. It only observes device 0.
    let status = unsafe { mesh_accelerator(operation, values.as_mut_ptr(), ceiling_mib) };
    ensure!(
        status == 0,
        "LibTorch accelerator operation {operation} failed ({status})"
    );
    ensure!(
        values.iter().all(|&v| v >= 0),
        "Negative allocator statistics"
    );
    Ok(values.map(i64::unsigned_abs))
}

/// Read the compiled capability separately from the runtime enable flag.
pub(super) fn flash_capabilities() -> Result<(bool, bool)> {
    let [available, enabled, _, _] = accelerator(5)?;
    ensure!(
        available <= 1 && enabled <= 1,
        "Unexpected attention capability"
    );
    Ok((available == 1, enabled == 1))
}

fn validate_request(request: &SampleRequest, diagnostic: bool) -> Result<()> {
    ensure!(
        request.variant == Variant::Turbo,
        "CUDA flow qualification supports Turbo only"
    );
    if diagnostic {
        ensure!(
            request.stage == Stage::Structure
                && request.seed == 42
                && request.until.is_none()
                && request.resume.is_none()
                && request.shape.is_none()
                && request.occupancy.is_none(),
            "Use a complete standalone Turbo structure pass at seed 42 for operator comparisons"
        );
    }
    // Precision is explicit in the request and every recovery record.
    // A worker-owned child must separately match its parent's f32 recipe.
    Ok(())
}

fn check_environment() -> Result<()> {
    super::cuda_child::validate_runtime()?;
    for (key, value) in [
        ("CUDA_VISIBLE_DEVICES", "0"),
        ("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
        ("NVIDIA_TF32_OVERRIDE", "0"),
        ("PYTORCH_ALLOC_CONF", "per_process_memory_fraction:0.5"),
    ] {
        ensure!(
            env::var(key).as_deref() == Ok(value),
            "Incorrect {key}. Use scripts/Use-MeshTorch.ps1 -Cuda in a private shell"
        );
    }
    Ok(())
}

/// A CUDA stage is a short, exclusive pass with a measured peak and a hard
/// private allocator ceiling. Every estimate separately budgets memory for
/// setup, pending reservations and the 2 GiB safety margin.
pub(super) struct CudaPass {
    ceiling_mib: u32,
    lease: RefCell<GpuLease>,
    baseline: [u64; 4],
}

impl CudaPass {
    pub(super) fn start(
        client: &Client,
        stage: NativeStage,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            stage != NativeStage::Pipeline,
            "A CUDA pass must select one operator group"
        );
        let ceiling_mib = stage.ceiling_mib();
        check_environment()?;
        let mut lease = GpuLease::acquire(
            client,
            Settings::default().for_backend(Backend::NativeCuda),
            Some(stage),
            cancel,
        )?;
        lease.before_stage(
            Settings::default().for_backend(Backend::NativeCuda),
            "LibTorch CUDA initialization",
            None,
            cancel,
        )?;
        // Require the intended board, not a remapped GPU or a multi-board host.
        GpuLease::check_board(cancel)?;
        let probe = tch::Tensor::f_zeros([1], (tch::Kind::Float, Device::Cuda(0)))?;
        drop(probe);
        let _ = accelerator_with_limit(4, ceiling_mib)?;
        let _ = accelerator(3)?;
        let baseline = accelerator(1)?;
        ensure!(
            baseline[0] == 0 && baseline[2] == 0,
            "Expected a fresh CUDA allocator"
        );
        Ok(Self {
            ceiling_mib,
            lease: RefCell::new(lease),
            baseline,
        })
    }
    pub(super) fn before(&self, stage: &str, cancel: &CancellationScope) -> Result<()> {
        let reserved = accelerator(2)?[0];
        self.lease.try_borrow_mut()?.before_stage(
            Settings::default().for_backend(Backend::NativeCuda),
            stage,
            Some(u32::try_from(reserved >> 20)?),
            cancel,
        )
    }
    pub(super) fn monitor(&self, cancel: &CancellationScope) -> Result<()> {
        self.lease.try_borrow_mut()?.monitor_cuda(cancel, || {
            let reserved = accelerator(2)?[0];
            Ok(u32::try_from(reserved >> 20)?)
        })
    }
    pub(super) fn block(&self, cancel: &CancellationScope) -> Result<()> {
        let _ = accelerator(0)?;
        self.monitor(cancel)
    }
    /// Keep a bounded number of sparse tiles outstanding in the CUDA stream.
    pub(super) fn tile(pass: Option<&Self>, index: i64, cancel: &CancellationScope) -> Result<()> {
        cancel.bail_if_cancelled()?;
        if let Some(gpu) = pass
            && index % 16 == 0
        {
            gpu.block(cancel)?;
        }
        Ok(())
    }

    pub(super) fn finish(
        &self,
        stage: String,
        cancel: &CancellationScope,
    ) -> Result<GpuStageMemory> {
        let _ = accelerator(0)?;
        let _ = self.lease.try_borrow_mut()?.observe(cancel)?;
        let [reserved, peak, allocated, active_peak] = accelerator(3)?;
        ensure!(
            reserved == 0 && allocated == 0,
            "CUDA still holds {allocated} allocated bytes and {reserved} reserved bytes after cache release"
        );
        let row = GpuStageMemory {
            stage,
            board: Some(self.lease.try_borrow_mut()?.observe(cancel)?),
            allocator_ceiling_mib: Some(self.ceiling_mib),
            reserved_before_bytes: self.baseline[0],
            peak_reserved_bytes: peak,
            incremental_reserved_bytes: peak
                .checked_sub(self.baseline[0])
                .ok_or_else(|| eyre::eyre!("Invalid allocator peak"))?,
            allocated_before_bytes: self.baseline[2],
            peak_allocated_bytes: active_peak,
        };
        ensure!(
            row.valid() && peak > 0 && active_peak > 0 && peak <= u64::from(self.ceiling_mib) << 20,
            "Invalid or oversized CUDA stage allocation"
        );
        Ok(row)
    }
}

impl Drop for CudaPass {
    fn drop(&mut self) {
        if let Err(e) = accelerator(3) {
            tracing::error!(error=%e, "Failed to empty this process's CUDA cache before exit");
        }
    }
}

pub(crate) fn sample_cuda(
    client: &Client,
    request: &SampleRequest,
    operators: Option<&Path>,
    evaluation: Option<StructureEvaluation>,
    attention_study: bool,
    observe: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<SampleReport> {
    cancel.bail_if_cancelled()?;
    validate_request(request, operators.is_some())?;
    ensure!(
        evaluation.is_none() || (operators.is_some() && request.precision == Precision::Bf16),
        "Use --evaluation only with --operators and --precision bf16"
    );
    ensure!(
        !attention_study || evaluation == Some(StructureEvaluation::FullAttention),
        "--attention-study requires --evaluation full-attention"
    );
    let probe = if let Some(root) = operators {
        ensure!(
            CudaMailbox::parent()?.is_none(),
            "Operator comparisons require a standalone pass"
        );
        // Reject incomplete, altered or unrelated traces before acquiring the
        // device. Recheck the actual bytes used for inference below.
        Some(OperatorProbe::open(
            root,
            &request.conditioning,
            attention_study,
            cancel,
        )?)
    } else {
        None
    };
    let (lease, mailbox) = CudaMailbox::attach(client, request)?;
    let owner = Arc::new(lease);
    let recovery = mailbox.as_ref().map(|parent| parent.recovery.clone());
    CudaMailbox::supervise(mailbox, observe, cancel, |mut notify| {
        let mut pass = CudaPass::start(client, request.stage.into(), cancel)?;
        // All tensor owners drop before the lease, including on failure.
        let mut result = {
            let mut job = Sampling::prepare_on(request, Some(&pass), cancel)?;
            ensure!(
                job.checkpoint.tokens <= 13_422,
                "The CUDA pass exceeds the qualified token count"
            );
            if let Some(folder) = recovery {
                ensure!(
                    job.recover(&folder, cancel)?.is_none(),
                    "Parent requested an already complete flow"
                );
            }
            if let Some(observer) = &probe {
                observer.check_input(&job.checkpoint.conditioning_sha256)?;
                if let Some(profile) = evaluation {
                    job.checkpoint.format = 3;
                    job.checkpoint.evaluation = Some(profile);
                }
            }
            pass.before("native flow parameter read", cancel)?;
            let mut network = Flow::load_on(
                client,
                Arc::clone(&owner),
                request.stage,
                request.variant,
                &mut notify,
                Some(&pass),
                cancel,
            )?;
            pass.before("native flow device transfer", cancel)?;
            network.move_to_cuda(&mut pass, cancel)?;
            job.image = job.image.f_to_device(Device::Cuda(0))?;
            job.rotation.move_to_cuda()?;
            pass.before("native flow evaluation", cancel)?;
            network.execute(
                job,
                notify,
                |step| {
                    let root = request
                        .output
                        .parent()
                        .ok_or_else(|| eyre::eyre!("Missing CUDA stage folder"))?;
                    CudaMailbox::checkpoint(root, &step)
                },
                Some(&mut pass),
                probe,
                cancel,
            )?
        };
        result.gpu_stage = Some(pass.finish(format!("{:?}", request.stage), cancel)?);
        Ok(result)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observations_require_the_original_whole_structure_trajectory() -> Result<()> {
        let control = SampleRequest {
            stage: Stage::Structure,
            variant: Variant::Turbo,
            seed: 42,
            precision: Precision::Bf16,
            conditioning: "image.f32".into(),
            occupancy: None,
            shape: None,
            output: "stage".into(),
            until: None,
            resume: None,
        };
        validate_request(&control, true)?;
        for changed in [
            SampleRequest {
                stage: Stage::Shape512,
                ..control.clone()
            },
            SampleRequest {
                variant: Variant::Stock,
                ..control.clone()
            },
            SampleRequest {
                seed: 0,
                ..control.clone()
            },
            SampleRequest {
                until: Some(1),
                ..control.clone()
            },
            SampleRequest {
                resume: Some("step".into()),
                ..control.clone()
            },
            SampleRequest {
                shape: Some("shape".into()),
                ..control.clone()
            },
            SampleRequest {
                occupancy: Some("grid".into()),
                ..control
            },
        ] {
            assert!(validate_request(&changed, true).is_err());
        }
        Ok(())
    }

    #[test]
    fn standalone_precision_selection_keeps_the_turbo_restriction() -> Result<()> {
        let mut request = SampleRequest {
            stage: Stage::Structure,
            variant: Variant::Turbo,
            seed: 42,
            precision: Precision::Bf16,
            conditioning: "image.f32".into(),
            occupancy: None,
            shape: None,
            output: "stage".into(),
            until: None,
            resume: None,
        };
        validate_request(&request, false)?;
        request.precision = Precision::F32;
        validate_request(&request, false)?;
        request.variant = Variant::Stock;
        assert!(validate_request(&request, false).is_err());
        request.precision = Precision::Bf16;
        assert!(validate_request(&request, false).is_err());
        Ok(())
    }
}
