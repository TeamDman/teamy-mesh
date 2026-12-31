use super::gpu_pass::GpuPass;
use super::process::hidden;
use super::process::probe;
use super::sample::Sample;
use crate::model::kandinsky::Capacity;
#[cfg(feature = "native-encoder")]
use crate::model::kandinsky::CapacityError;
use crate::model::kandinsky::Component;
#[cfg(feature = "native-encoder")]
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::Exporter;
use crate::sdk::GpuAdmission;
use crate::sdk::GpuBoardSamples;
use crate::sdk::Settings;
use crate::sdk::Variant;
use eyre::Result;
use eyre::bail;
use eyre::ensure;
#[cfg(windows)]
use std::io::Error;
use std::process;
use std::process::Command;
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;
#[cfg(windows)]
use windows::Win32::Foundation::ERROR_FILE_NOT_FOUND;
#[cfg(windows)]
use windows::Win32::Foundation::HANDLE;
#[cfg(windows)]
use windows::Win32::Foundation::WAIT_ABANDONED;
#[cfg(windows)]
use windows::Win32::Foundation::WAIT_OBJECT_0;
#[cfg(windows)]
use windows::Win32::Foundation::WAIT_TIMEOUT;
#[cfg(windows)]
use windows::Win32::System::Registry::HKEY_CURRENT_USER;
#[cfg(windows)]
use windows::Win32::System::Registry::RRF_RT_REG_DWORD;
#[cfg(windows)]
use windows::Win32::System::Registry::RegGetValueW;
#[cfg(windows)]
use windows::Win32::System::Threading::CreateMutexW;
#[cfg(windows)]
use windows::Win32::System::Threading::ReleaseMutex;
#[cfg(windows)]
use windows::Win32::System::Threading::WaitForSingleObject;
#[cfg(windows)]
use windows::core::Owned;
#[cfg(windows)]
use windows::core::w;

/// Ownership and release are thread-affine. Held across verification, warm idle and shutdown.
pub(crate) struct GpuLease {
    #[cfg(windows)]
    mutex: Owned<HANDLE>,
    client: Client,
    abandoned: bool,
    last_check: Instant,
    board: GpuBoardSamples,
    pass: GpuPass,
    live_reference: bool,
}

#[cfg(windows)]
pub(crate) fn game_check() -> Result<()> {
    let mut id = 0_u32;
    let mut size = 4_u32;
    // SAFETY: A DWORD output buffer and its live size pointer are provided. No key is retained.
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            w!("Software\\Valve\\Steam"),
            w!("RunningAppID"),
            RRF_RT_REG_DWORD,
            None,
            Some((&raw mut id).cast()),
            Some(&raw mut size),
        )
    };
    if status != ERROR_FILE_NOT_FOUND {
        status.ok()?;
    }
    ensure!(
        id == 0,
        "A Steam app is running. Mesh has deferred generation"
    );
    ensure!(
        !super::foreground::game_activity()?,
        "Game activity detected. Mesh has deferred generation"
    );
    Ok(())
}
#[cfg(not(windows))]
pub(crate) fn game_check() -> Result<()> {
    bail!("The guarded GPU workflow requires Windows and rootless Podman WSL")
}

pub(crate) fn assess_gpu(
    client: &Client,
    variant: Variant,
    exporter: Exporter,
    pass: GpuPass,
    cancel: &CancellationScope,
) -> Result<GpuAdmission> {
    cancel.bail_if_cancelled()?;
    let mut report = sample(cancel)?.budget(
        variant,
        exporter,
        pass,
        None,
        client.effective_pending_gpu_mib()?,
    )?;
    // The advisory check never holds the device across slow driver queries.
    let activity = if pass == GpuPass::Reference {
        game_check()
    } else {
        GpuLease::check_board(cancel)
    };
    let availability = activity.and_then(|()| {
        cancel.bail_if_cancelled()?;
        let lease = GpuLease::claim(client)?;
        ensure!(
            !lease.abandoned,
            "The preceding GPU owner exited unexpectedly. Recheck admission"
        );
        Ok(())
    });
    // A cancelled board query is not a capacity decision.
    cancel.bail_if_cancelled()?;
    if let Err(error) = availability {
        report.eligible = false;
        report.reason = Some(report.reason.map_or_else(
            || format!("{error:#}"),
            |memory| format!("{error:#}. {memory}"),
        ));
    }
    Ok(report)
}

impl Client {
    /// Read the live board and startup limits, leaving ownership unchanged.
    /// # Errors
    /// Game activity, a different board or an unavailable reservation blocks the check.
    pub fn kandinsky_capacity(
        &self,
        component: Component,
        cancel: &CancellationScope,
    ) -> Result<Capacity> {
        GpuLease::check_board(cancel)?;
        let reading = sample(cancel)?;
        let pending = self.effective_pending_gpu_mib()?;
        game_check()?;
        reading.kandinsky(component, pending)
    }

    /// Read the hard allocator ceiling and additional reserves for the native worker.
    /// # Errors
    /// Rejects active games, unsupported devices and invalid reservation records.
    pub fn kandinsky_native_capacity(
        &self,
        component: Component,
        cancel: &CancellationScope,
    ) -> Result<Capacity> {
        Ok(self.kandinsky_capacity(component, cancel)?.native())
    }
}

fn sample(cancel: &CancellationScope) -> Result<Sample> {
    let mut command = Command::new("nvidia-smi");
    command.args(["-i", "0", "-q", "-x"]);
    let xml = probe(hidden(&mut command), cancel, Duration::from_secs(8))?;
    Sample::driver(&xml, process::id())
}

impl GpuLease {
    #[cfg(windows)]
    fn claim(client: &Client) -> Result<Self> {
        // SAFETY: No security descriptor is supplied and the wide mutex name is static.
        let raw = unsafe { CreateMutexW(None, false, w!("Local\\TeamyInferenceBenchmarkGpu0"))? };
        // SAFETY: CreateMutexW returned one owned kernel handle.
        let mutex = unsafe { Owned::new(raw) };
        // SAFETY: The handle stays live throughout this non-blocking acquisition.
        let abandoned = match unsafe { WaitForSingleObject(*mutex, 0) } {
            WAIT_OBJECT_0 => false,
            WAIT_ABANDONED => {
                tracing::warn!(
                    "Previous inference owner exited unexpectedly. Rechecking GPU state"
                );
                true
            }
            WAIT_TIMEOUT => {
                bail!("Another Teamy inference workload owns GPU 0");
            }
            _ => {
                return Err(Error::last_os_error().into());
            }
        };
        Ok(Self {
            client: client.clone(),
            abandoned,
            mutex,
            last_check: Instant::now(),
            board: GpuBoardSamples::default(),
            pass: GpuPass::Reference,
            live_reference: false,
        })
    }
    #[cfg(not(windows))]
    fn claim(_: &Client) -> Result<Self> {
        bail!("Mesh GPU requires the Windows guard")
    }

    /// Keep the common mutex across gaps between supervised passes.
    /// This grants no device access. Each pass still acquires and checks
    /// its own budget recursively on the owning thread.
    #[cfg(feature = "native-encoder")]
    pub(crate) fn hold_session(client: &Client) -> Result<Self> {
        let lease = Self::claim(client)?;
        ensure!(
            !lease.abandoned,
            "The preceding GPU owner exited unexpectedly. Recheck admission"
        );
        Ok(lease)
    }

    #[cfg(feature = "native-encoder")]
    pub(crate) fn acquire_kandinsky(
        client: &Client,
        component: Component,
        cancel: &CancellationScope,
    ) -> Result<(Self, u32)> {
        cancel.bail_if_cancelled()?;
        let mut lease = Self::hold_session(client)?;
        Self::check_board(cancel)?;
        let mut ceiling = 0;
        for i in 0..3 {
            if i > 0 {
                for _ in 0..10 {
                    cancel.bail_if_cancelled()?;
                    thread::sleep(Duration::from_millis(100));
                }
            }
            let reading = sample(cancel)?;
            let pending = client.effective_pending_gpu_mib()?;
            let capacity = reading.kandinsky(component, pending)?.native();
            if let Some(blocker) = capacity.blocker {
                bail!(CapacityError::Blocked(blocker));
            }
            ensure!(
                capacity.room_for_cold_start,
                CapacityError::Device {
                    phase: component.name().to_owned(),
                    required_mib: capacity.required_free_mib,
                    available_mib: capacity.board_free_mib,
                    utilization: Some(capacity.utilization_percent)
                }
            );
            // A separate process limit also applies to native CUDA passes.
            // CUDA reports exact device bytes. The board's rounded 24,564
            // MiB can overstate physical memory by a fraction of a MiB.
            // Stay strictly below half of the minimum supported 24,500 MiB.
            ceiling = capacity.allocator_ceiling_mib;
            reading.record(pending, &mut lease.board)?;
            game_check()?;
        }
        lease.last_check = Instant::now();
        Ok((lease, ceiling))
    }

    #[cfg(feature = "native-encoder")]
    pub(crate) fn check_kandinsky(
        &mut self,
        component: Component,
        stage: Option<&str>,
        cancel: &CancellationScope,
        reserved: impl FnOnce() -> Result<u32>,
    ) -> Result<()> {
        cancel.bail_if_cancelled()?;
        game_check()?;
        if stage.is_none() && self.last_check.elapsed() < Duration::from_secs(4) {
            return Ok(());
        }
        let resident = reserved()?;
        let reading = sample(cancel)?;
        let pending = self.client.effective_pending_gpu_mib()?;
        let capacity = reading.kandinsky(component, pending)?.native();
        if let Some(blocker) = capacity.blocker {
            bail!(CapacityError::Blocked(blocker));
        }
        let needed = capacity.required_active_mib(resident);
        ensure!(
            capacity.board_free_mib >= needed,
            CapacityError::Device {
                phase: stage.unwrap_or("active pass").to_owned(),
                required_mib: needed,
                available_mib: capacity.board_free_mib,
                utilization: None
            }
        );
        reading.record(pending, &mut self.board)?;
        game_check()?;
        self.last_check = Instant::now();
        Ok(())
    }

    pub(crate) fn check_board(cancel: &CancellationScope) -> Result<()> {
        let mut command = Command::new("nvidia-smi");
        command.args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]);
        let output = probe(hidden(&mut command), cancel, Duration::from_secs(8))?;
        ensure!(
            output.trim() == "NVIDIA GeForce RTX 4090, 24564",
            "Expected the single qualified RTX 4090"
        );
        cancel.bail_if_cancelled()?;
        game_check()
    }

    pub(crate) fn acquire(
        client: &Client,
        settings: Settings,
        pass: GpuPass,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let mut lease = Self::claim(client)?;
        ensure!(
            !lease.abandoned,
            "The preceding GPU owner exited unexpectedly. Recheck admission"
        );
        if pass != GpuPass::Reference {
            Self::check_board(cancel)?;
        }
        lease.pass = pass;
        for i in 0..3 {
            if i > 0 {
                for _ in 0..10 {
                    cancel.bail_if_cancelled()?;
                    thread::sleep(Duration::from_millis(100));
                }
            }
            lease.before_stage(settings, "cold launch", None, cancel)?;
        }
        // Only an admitted Podman reference can own the WSL context.
        lease.live_reference = pass.native().is_none();
        lease.last_check = Instant::now();
        Ok(lease)
    }
    pub(crate) fn before_stage(
        &mut self,
        settings: Settings,
        stage: &str,
        resident_mib: Option<u32>,
        cancel: &CancellationScope,
    ) -> Result<()> {
        cancel.bail_if_cancelled()?;
        game_check()?;
        let reading = sample(cancel)?.for_owner(self.live_reference);
        let pending = self.client.effective_pending_gpu_mib()?;
        reading
            .budget(
                settings.variant,
                settings.exporter,
                self.pass,
                resident_mib,
                pending,
            )?
            .require(stage)?;
        reading.record(pending, &mut self.board)?;
        game_check()?;
        self.last_check = Instant::now();
        Ok(())
    }
    fn record_capacity(&mut self, cancel: &CancellationScope) -> Result<()> {
        let reading = sample(cancel)?.for_owner(self.live_reference);
        let pending = self.client.effective_pending_gpu_mib()?;
        reading.reserve(pending)?;
        reading.record(pending, &mut self.board)?;
        self.last_check = Instant::now();
        Ok(())
    }
    pub(crate) fn observe(&mut self, cancel: &CancellationScope) -> Result<GpuBoardSamples> {
        cancel.bail_if_cancelled()?;
        game_check()?;
        self.record_capacity(cancel)?;
        Ok(self.board.clone())
    }
    /// On an active CUDA pass, preserve room for the unallocated part of
    /// the enforced ceiling as well as all other published reservations.
    #[cfg(feature = "native-encoder")]
    pub(crate) fn monitor_cuda(
        &mut self,
        cancel: &CancellationScope,
        reserved: impl FnOnce() -> Result<u32>,
    ) -> Result<()> {
        cancel.bail_if_cancelled()?;
        game_check()?;
        ensure!(self.pass.native().is_some(), "Missing native CUDA lease");
        if self.last_check.elapsed() >= Duration::from_secs(4) {
            let settings = Settings::default().for_backend(Backend::NativeCuda);
            self.before_stage(settings, "active native pass", Some(reserved()?), cancel)?;
        }
        Ok(())
    }
    pub(crate) fn monitor(&mut self, cancel: &CancellationScope) -> Result<()> {
        cancel.bail_if_cancelled()?;
        game_check()?;
        if self.last_check.elapsed() >= Duration::from_secs(4) {
            self.record_capacity(cancel)?;
        }
        Ok(())
    }
}
#[cfg(windows)]
impl Drop for GpuLease {
    fn drop(&mut self) {
        // SAFETY: Acquisition and drop run on the same thread, exactly once on success.
        if let Err(error) = unsafe { ReleaseMutex(*self.mutex) } {
            tracing::error!(%error,"GPU mutex release failed");
        }
    }
}
