use super::Component;
use crate::sdk::GpuAdmission;
use crate::sdk::GpuBlocker;
use eyre::Result;
use eyre::ensure;
use facet::Facet;

/// A current sample, never a lease. The caller must own the common GPU
/// mutex during actual execution. The hard caps are qualification limits,
/// not measurements of this machine.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct Capacity {
    pub component: Component,
    pub board_free_mib: u32,
    pub total_mib: u32,
    /// Informational. Desktop rendering and live transcription count here.
    pub utilization_percent: u32,
    #[facet(default)]
    pub blocker: Option<GpuBlocker>,
    pub pending_mib: u32,
    pub safety_mib: u32,
    pub setup_mib: u32,
    pub device_allowance_mib: u32,
    pub allocator_ceiling_mib: u32,
    pub required_free_mib: u32,
    pub room_for_cold_start: bool,
}
impl Capacity {
    /// Remaining growth plus non-allocator allowance, reservations and
    /// reserve. Never credit another process's memory or unobserved bytes.
    #[cfg(any(test, feature = "native-encoder"))]
    pub(crate) fn required_active_mib(&self, resident: u32) -> u32 {
        let observed = self.total_mib - self.board_free_mib;
        self.required_free_mib
            - self.setup_mib
            - resident.min(observed).min(self.allocator_ceiling_mib)
    }

    /// The native implementation streams geometry within its verified hard
    /// limit (11,606 MiB measured decode peak on the synthetic caddy). Preserve
    /// the independent setup, device, safety and pending reservation charges.
    pub(crate) fn native(mut self) -> Self {
        let active = self.allocator_ceiling_mib.min(12_240);
        self.required_free_mib -= self.allocator_ceiling_mib - active;
        self.allocator_ceiling_mib = active;
        self.room_for_cold_start =
            self.blocker.is_none() && self.board_free_mib >= self.required_free_mib;
        self
    }

    pub(crate) fn measured(
        component: Component,
        free: u32,
        total: u32,
        utilization: u32,
        pending: u32,
        blocker: Option<GpuBlocker>,
    ) -> Result<Self> {
        ensure!(
            total == 24_564 && free <= total && utilization <= 100,
            "Unsupported Kandinsky3D GPU sample"
        );
        // The initial full geometry envelope covers upstream's 15.79 GiB
        // model-offloaded FA2 run. The texture limit is for sequential offload.
        let cap: u32 = match component {
            // 4,400 MiB peak in the pinned 1024 + 768 encoder probe.
            Component::Encoder => 6_144,
            Component::Geometry => 16_384,
            Component::Texture => 14_336,
        };
        let setup = GpuAdmission::SETUP_MIB;
        let safety = GpuAdmission::SAFETY_MIB;
        let extra = 1024;
        let required = (cap + extra + setup + safety)
            .checked_add(pending)
            .ok_or_else(|| eyre::eyre!("GPU reservations exceed capacity"))?;
        Ok(Self {
            component,
            board_free_mib: free,
            total_mib: total,
            utilization_percent: utilization,
            blocker,
            pending_mib: pending,
            safety_mib: safety,
            setup_mib: setup,
            device_allowance_mib: extra,
            allocator_ceiling_mib: cap,
            required_free_mib: required,
            room_for_cold_start: blocker.is_none() && free >= required,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_geometry_enforces_its_actual_allocation_and_all_reserves() -> Result<()> {
        let required = 12_240 + 1024 + 2048 + GpuAdmission::SETUP_MIB;
        let reference = Capacity::measured(Component::Geometry, required, 24_564, 34, 0, None)?;
        assert!(!reference.room_for_cold_start);
        assert!(reference.clone().native().room_for_cold_start);
        assert_eq!(reference.native().allocator_ceiling_mib, 12_240);
        assert!(
            !Capacity::measured(Component::Geometry, required, 24_564, 34, 1, None)?
                .native()
                .room_for_cold_start
        );
        assert!(
            !Capacity::measured(
                Component::Geometry,
                required,
                24_564,
                100,
                0,
                Some(GpuBlocker::Compute)
            )?
            .native()
            .room_for_cold_start
        );
        Ok(())
    }
    #[test]
    fn active_pass_credits_only_observed_allocator_bytes() -> Result<()> {
        let sample = Capacity::measured(Component::Encoder, 24_064, 24_564, 85, 1024, None)?;
        assert_eq!(sample.required_active_mib(0), 6144 + 1024 + 2048 + 1024);
        assert_eq!(
            sample.required_active_mib(9999),
            6144 + 1024 + 2048 + 1024 - 500
        );
        let full = Capacity::measured(Component::Encoder, 8192, 24_564, 100, 1024, None)?;
        assert_eq!(full.required_active_mib(8000), 1024 + 2048 + 1024);
        Ok(())
    }

    #[test]
    fn all_components_charge_reservations_and_setup() -> Result<()> {
        for component in Component::ALL {
            let sample = Capacity::measured(component, 24_564, 24_564, 0, 0, None)?;
            let need = sample.required_free_mib;
            assert!(sample.safety_mib >= 2048 && sample.room_for_cold_start);
            assert!(Capacity::measured(component, need, 24_564, 34, 0, None)?.room_for_cold_start);
            assert!(!Capacity::measured(component, need, 24_564, 34, 1, None)?.room_for_cold_start);
            assert!(Capacity::measured(component, need, 24_564, 100, 0, None)?.room_for_cold_start);
            assert!(
                !Capacity::measured(component, need - 1, 24_564, 0, 0, None)?.room_for_cold_start
            );
            assert!(
                !Capacity::measured(component, need, 24_564, 0, 0, Some(GpuBlocker::Compute))?
                    .room_for_cold_start
            );
            let _ = Capacity::measured(component, need, 24_564, 34, u32::MAX, None)
                .expect_err("reservation overflow");
        }
        Ok(())
    }
}
