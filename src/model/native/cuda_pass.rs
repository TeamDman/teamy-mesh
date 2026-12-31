use super::Flow;
use super::SampleReport;
use super::SampleRequest;
use super::Sampling;
use super::coarse_control;
use super::cuda_mailbox::CudaMailbox;
use super::kandinsky_headroom;
use super::operator_probe::AttentionStudy;
use super::operator_probe::OperatorProbe;
use super::page_plan::PagePlan;
use super::session_scope;
use super::session_weights;
use super::stream_control;
use crate::model::Precision;
use crate::model::Stage;
use crate::model::StructureEvaluation;
use crate::model::kandinsky::Component;
use crate::reference::GpuLease;
use crate::reference::GpuPass;
use crate::sdk::Backend;
use crate::sdk::CUDA_ENVIRONMENT;
use crate::sdk::Client;
use crate::sdk::GpuStageMemory;
use crate::sdk::NativeStage;
use crate::sdk::Progress;
use crate::sdk::Settings;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use std::cell::Cell;
use std::cell::RefCell;
use std::env;
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use std::time::Instant;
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
    // A worker-owned child must match its recorded parent's precision.
    Ok(())
}

pub(crate) fn check_environment() -> Result<()> {
    super::cuda_child::validate_runtime()?;
    for (key, value) in CUDA_ENVIRONMENT {
        ensure!(
            env::var(key).as_deref() == Ok(value),
            "Incorrect {key}. Use scripts/Use-MeshTorch.ps1 -Cuda in a private shell"
        );
    }
    Ok(())
}

thread_local! {
    // The worker runs successive model phases on its owner thread. The
    // driver's utilization sample can still include the just-finished phase
    // for up to one second after its final synchronization.
    static LAST_KANDINSKY_RELEASE: Cell<Option<Instant>> = const { Cell::new(None) };
}

fn wait_for_previous_pass(cancel: &CancellationScope) -> Result<()> {
    // Wait outside the shared mutex. Admission still requires three fresh,
    // consecutive samples satisfying the same cold-start limits.
    if let Some(end) = LAST_KANDINSKY_RELEASE.get() {
        let settle = Duration::from_millis(1100);
        loop {
            cancel.bail_if_cancelled()?;
            let remaining = settle.saturating_sub(end.elapsed());
            if remaining.is_zero() {
                break;
            }
            thread::sleep(remaining.min(Duration::from_millis(50)));
        }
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
    kandinsky: Option<Component>,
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
            GpuPass::Native(stage),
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
        if session_scope::active(stage)? {
            let [reserved, _, allocated, _] = accelerator(3)?;
            ensure!(
                reserved == 0 && allocated == 0,
                "CUDA session still holds allocations before the next stage"
            );
            let _ = accelerator_with_limit(6, ceiling_mib)?;
        } else {
            let _ = accelerator_with_limit(4, ceiling_mib)?;
            let _ = accelerator(3)?;
        }
        let baseline = accelerator(1)?;
        ensure!(
            baseline[0] == 0 && baseline[2] == 0,
            "Expected a fresh CUDA allocator"
        );
        Ok(Self {
            ceiling_mib,
            lease: RefCell::new(lease),
            baseline,
            kandinsky: None,
        })
    }
    pub(super) fn start_kandinsky(
        client: &Client,
        component: Component,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        check_environment()?;
        wait_for_previous_pass(cancel)?;
        kandinsky_headroom(0)?;
        let (lease, ceiling_mib) = GpuLease::acquire_kandinsky(client, component, cancel)?;
        cancel.bail_if_cancelled()?;
        drop(tch::Tensor::f_zeros(
            [1],
            (tch::Kind::Float, Device::Cuda(0)),
        )?);
        let [reserved, _, allocated, _] = accelerator(3)?;
        ensure!(
            reserved == 0 && allocated == 0,
            "Previous Kandinsky3D stage retained CUDA memory"
        );
        let _ = accelerator_with_limit(7, ceiling_mib)?;
        let baseline = accelerator(1)?;
        ensure!(
            baseline[0] == 0 && baseline[2] == 0,
            "Expected a fresh CUDA allocator"
        );
        Ok(Self {
            ceiling_mib,
            lease: RefCell::new(lease),
            baseline,
            kandinsky: Some(component),
        })
    }
    pub(super) fn before(&self, stage: &str, cancel: &CancellationScope) -> Result<()> {
        if let Some(component) = self.kandinsky {
            kandinsky_headroom(0)?;
            return self.lease.try_borrow_mut()?.check_kandinsky(
                component,
                Some(stage),
                cancel,
                || Ok(u32::try_from(accelerator(2)?[0] >> 20)?),
            );
        }
        session_weights::watch()?;
        let reserved = accelerator(2)?[0];
        self.lease.try_borrow_mut()?.before_stage(
            Settings::default().for_backend(Backend::NativeCuda),
            stage,
            Some(u32::try_from(reserved >> 20)?),
            cancel,
        )
    }
    pub(super) fn monitor(&self, cancel: &CancellationScope) -> Result<()> {
        if let Some(component) = self.kandinsky {
            kandinsky_headroom(0)?;
            return self
                .lease
                .try_borrow_mut()?
                .check_kandinsky(component, None, cancel, || {
                    Ok(u32::try_from(accelerator(2)?[0] >> 20)?)
                });
        }
        session_weights::watch()?;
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

    /// Finish pending work and release only unused cache, retaining live weights.
    #[cfg(mesh_cuda_warp)]
    pub(super) fn trim(&self, cancel: &CancellationScope) -> Result<()> {
        self.monitor(cancel)?;
        let _ = accelerator(3)?;
        self.monitor(cancel)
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
            attention_cache_bytes: None,
            residual_page_bytes: None,
            attention_layout: None,
            session_pid: None,
            flow_transfer: None,
            texture_transfer: None,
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
        if self.kandinsky.is_some() {
            LAST_KANDINSKY_RELEASE.set(Some(Instant::now()));
        }
    }
}

fn open_control(
    request: &SampleRequest,
    operators: Option<&Path>,
    evaluation: Option<StructureEvaluation>,
    attention_study: AttentionStudy,
    cancel: &CancellationScope,
) -> Result<(Option<OperatorProbe>, Option<String>)> {
    let streamed = evaluation.is_some_and(StructureEvaluation::streamed);
    validate_request(request, operators.is_some() && !streamed)?;
    ensure!(
        !streamed || matches!(request.stage, Stage::Shape1024 | Stage::Texture),
        "The streamed control requires the pinned high-resolution caddy"
    );
    ensure!(
        evaluation.is_none()
            || ((operators.is_some() || request.stage == Stage::Shape512 || streamed)
                && request.precision == Precision::Bf16),
        "Use --evaluation only with --operators and --precision bf16 for structure, or a pinned sparse control"
    );
    ensure!(
        attention_study == AttentionStudy::Off
            || evaluation == Some(StructureEvaluation::FullAttention),
        "An attention study requires --evaluation full-attention"
    );
    ensure!(
        (attention_study != AttentionStudy::Warp
            && !evaluation.is_some_and(StructureEvaluation::uses_warp))
            || cfg!(mesh_cuda_warp),
        "Rebuild the optional kernel with TEAMY_MESH_BUILD_WARP=1"
    );
    if operators.is_some() || evaluation.is_some() {
        ensure!(
            CudaMailbox::parent()?.is_none(),
            "Operator comparisons require a standalone pass"
        );
    }
    ensure!(
        !evaluation.is_some_and(StructureEvaluation::sparse_phases)
            || request.stage == Stage::Shape512,
        "Sparse rotary comparisons require shape512"
    );
    let mut expected_shape = None;
    if streamed {
        expected_shape = stream_control::validate(request, evaluation, cancel)?;
        let last = if request.stage == Stage::Texture {
            12
        } else {
            4
        };
        ensure!(
            operators.is_none()
                || (request.resume.is_none() && request.until.unwrap_or(last) == last),
            "Operator traces require a complete fresh sparse trajectory"
        );
    }
    let probe = if let Some(root) = operators {
        // Reject incomplete, altered or unrelated traces before acquiring the
        // device. Recheck the actual bytes used for inference below.
        Some(OperatorProbe::open(
            root,
            &request.conditioning,
            request.stage,
            attention_study,
            evaluation.is_some_and(StructureEvaluation::uses_warp),
            cancel,
        )?)
    } else {
        if let Some(control) = evaluation.filter(|_| !streamed) {
            coarse_control::validate(request, control, cancel)?;
        }
        None
    };
    Ok((probe, expected_shape))
}

fn check_profile(
    job: &mut Sampling,
    worker_format: Option<u32>,
    expected_shape: Option<&str>,
    pass: &CudaPass,
    cancel: &CancellationScope,
) -> Result<bool> {
    cancel.bail_if_cancelled()?;
    let state = &mut job.checkpoint;
    if let Some(format) = worker_format {
        ensure!(
            state.precision == Precision::Bf16
                && state.evaluation == Some(StructureEvaluation::bf16_worker(state.stage))
                && StructureEvaluation::worker_extent(
                    state.stage,
                    state.tokens,
                    state.occupancy_sha256.as_deref()
                ),
            "Unexpected BF16 worker profile or input grid"
        );
        state.format = format;
    } else if let Some(profile) = state.evaluation {
        ensure!(
            profile.supports(state.stage, state.tokens),
            "Invalid evaluation dimensions"
        );
        if state.stage == Stage::Shape512 {
            coarse_control::verify(state)?;
        }
        if profile.streamed() {
            stream_control::verify(state, expected_shape)?;
        }
    }
    if !state.evaluation.is_some_and(StructureEvaluation::streamed) {
        ensure!(
            state.tokens <= 13_422,
            "The CUDA pass exceeds the qualified token count"
        );
        return Ok(false);
    }
    pass.before("streamed attention checks", cancel)?;
    #[cfg(mesh_cuda_warp)]
    {
        let plan = PagePlan::for_checkpoint(state)?;
        let kernel = super::warp::Warp::open(cancel)?.for_stream(plan.kernel);
        kernel.verify_stream(cancel)?;
        if plan.layout.is_some() {
            kernel.verify_cached(cancel)?;
        }
        kernel.close()?;
        pass.block(cancel)?;
        tracing::info!("Verified streamed attention segments and final rows");
        Ok(true)
    }
    #[cfg(not(mesh_cuda_warp))]
    eyre::bail!("Streamed attention needs the optional kernel");
}

pub(crate) fn sample_cuda(
    client: &Client,
    request: &SampleRequest,
    operators: Option<&Path>,
    evaluation: Option<StructureEvaluation>,
    attention_study: AttentionStudy,
    observe: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<SampleReport> {
    cancel.bail_if_cancelled()?;
    let (probe, expected_shape) =
        open_control(request, operators, evaluation, attention_study, cancel)?;
    let (lease, mailbox) = CudaMailbox::attach(client, request)?;
    let worker_format = mailbox
        .as_ref()
        .and_then(|p| StructureEvaluation::worker_format(p.backend));
    let evaluation = if worker_format.is_some() {
        ensure!(
            cfg!(mesh_cuda_warp) && evaluation.is_none() && probe.is_none(),
            "BF16 workers need the optional kernel and a plain parent request"
        );
        Some(StructureEvaluation::bf16_worker(request.stage))
    } else {
        evaluation
    };
    let owner = Arc::new(lease);
    let recovery = mailbox.as_ref().map(|parent| parent.recovery.clone());
    CudaMailbox::supervise(mailbox, observe, cancel, |mut notify| {
        let mut pass = CudaPass::start(client, request.stage.into(), cancel)?;
        // All tensor owners drop before the lease, including on failure.
        let (mut result, transfer) = {
            let mut job = Sampling::prepare_on(request, Some(&pass), evaluation, cancel)?;
            let streamed = check_profile(
                &mut job,
                worker_format,
                expected_shape.as_deref(),
                &pass,
                cancel,
            )?;
            if let Some(folder) = recovery {
                ensure!(
                    job.recover(&folder, cancel)?.is_none(),
                    "Parent requested an already complete flow"
                );
            }
            if let Some(observer) = &probe {
                observer.check_input(&job.checkpoint.conditioning_sha256)?;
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
            let transfer = network.move_to_cuda(&mut pass, &mut notify, cancel)?;
            job.image = job.image.f_to_device(Device::Cuda(0))?;
            if !streamed {
                job.rotation.move_to_cuda(evaluation)?;
            }
            pass.before("native flow evaluation", cancel)?;
            let report = network.execute(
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
            )?;
            (report, transfer)
        };
        let mut memory = pass.finish(format!("{:?}", request.stage), cancel)?;
        memory.flow_transfer = transfer;
        ensure!(memory.valid(), "Invalid CUDA parameter transfer");
        let plan = PagePlan::for_checkpoint(&result.checkpoint)?;
        if plan.layout.is_some() {
            memory.attention_layout = plan.layout;
            // The guarded kernel validated the exact dimensions of these
            // three BF16 arrays. Count the payload once, excluding padding,
            // transposes and outputs. The allocator peak already includes it.
            let rows = u64::try_from(result.checkpoint.tokens)?;
            memory.attention_cache_bytes = rows.checked_mul(GpuStageMemory::QKV_ROW_BYTES);
            if plan.residual() {
                memory.residual_page_bytes = rows.checked_mul(GpuStageMemory::QKV_ROW_BYTES / 3);
            }
            ensure!(
                memory.attention_cache_bytes.is_some() && memory.valid(),
                "Inconsistent resident QKV budget"
            );
        }
        result.gpu_stage = Some(memory);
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
