use super::Client;
use super::Exporter;
use super::NativeStage;
use super::Variant;
use crate::reference::assess_gpu;
use eyre::Result;
use eyre::bail;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Cold-start estimate for the selected GPU execution. No CUDA context, weights
/// or container are created. All sizes in this receipt are binary MiB.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct GpuAdmission {
    pub variant: Variant,
    pub exporter: Exporter,
    /// Present only for a specific native CUDA pass or the full native job.
    #[facet(default)]
    pub native_stage: Option<NativeStage>,
    /// Measured private allocator peak. Native admission budgets the harder limit below.
    pub torch_peak_reserved_mib: u32,
    /// Enforced on the native process before any parameter transfer.
    #[facet(default)]
    pub allocator_ceiling_mib: Option<u32>,
    pub setup_allowance_mib: u32,
    pub non_torch_allowance_mib: u32,
    pub resident_credit_mib: u32,
    pub pending_mib: u32,
    pub safety_mib: u32,
    pub required_free_mib: u32,
    pub free_mib: u32,
    pub total_mib: u32,
    pub utilization_percent: u32,
    pub eligible: bool,
    pub reason: Option<String>,
}

impl GpuAdmission {
    pub(crate) const SAFETY_MIB: u32 = 2048;
    /// Minimum observed device-minus-allocator gap across exporters. The
    /// historical desktop is included. Budget once before CUDA initialization.
    pub(crate) const SETUP_MIB: u32 = 1662;
    /// Inspect current capacity for an isolated reference run. A transient
    /// snapshot never authorizes a future load. The owner rechecks under lease.
    ///
    /// # Errors
    /// Fails on unknown telemetry, invalid settings or a missing Windows guard.
    pub fn inspect(
        variant: Variant,
        exporter: Exporter,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        Client::local()?.gpu_admission(variant, exporter, cancel)
    }

    /// Maxima across the matched cold and warm caddy passes, rounded up.
    /// Charge the full difference between peak device use and peak `PyTorch`
    /// reserve as a conservative extra allowance. This includes the original
    /// desktop baseline. It is not a measured driver-only allocation.
    pub(crate) fn peaks(variant: Variant, exporter: Exporter) -> Result<(u32, u32)> {
        let (reserved, board) = match (variant, exporter) {
            (Variant::Turbo, Exporter::Hybrid) => (16_552, 18_246),
            (Variant::Stock, Exporter::Hybrid) => (17_088, 18_782),
            (Variant::Turbo, Exporter::Native) => (16_552, 18_214),
            (Variant::Stock, Exporter::Native) => (17_088, 18_750),
            (Variant::Turbo, Exporter::Voyager) => (16_626, 19_223),
            (Variant::Stock, Exporter::Voyager) => (16_650, 19_215),
            (_, Exporter::Rust) => {
                bail!("For the Rust exporter, select a native CUDA stage or use CPU execution");
            }
        };
        Ok((reserved, board - reserved - Self::SETUP_MIB))
    }

    pub(crate) fn require(&self, stage: &str) -> Result<()> {
        ensure!(
            self.eligible,
            "GPU stage {stage} deferred. {}",
            self.reason.as_deref().unwrap_or("GPU unavailable")
        );
        Ok(())
    }
}

impl Client {
    /// Inspect this profile's current additional pending memory and the GPU lease.
    ///
    /// # Errors
    /// Propagates telemetry, reservation and unsupported-backend errors.
    pub fn gpu_admission(
        &self,
        variant: Variant,
        exporter: Exporter,
        cancel: &CancellationScope,
    ) -> Result<GpuAdmission> {
        assess_gpu(self, variant, exporter, None, cancel)
    }

    /// Read an estimate for one fixed native Turbo pass without initializing the device.
    ///
    /// # Errors
    /// Propagates driver and reservation errors.
    pub fn native_admission(
        &self,
        stage: NativeStage,
        cancel: &CancellationScope,
    ) -> Result<GpuAdmission> {
        assess_gpu(self, Variant::Turbo, Exporter::Rust, Some(stage), cancel)
    }
}
