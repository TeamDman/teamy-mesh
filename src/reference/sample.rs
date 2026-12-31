use super::gpu_pass::GpuPass;
use crate::model::kandinsky::Capacity;
use crate::model::kandinsky::Component;
use crate::sdk::Exporter;
use crate::sdk::GpuAdmission;
use crate::sdk::GpuBlocker;
use crate::sdk::GpuBoardSamples;
use crate::sdk::NativeStage;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
#[cfg(test)]
use std::str::FromStr;

mod driver;

/// A contemporaneous board reading, including other processes and the desktop.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Sample {
    free: u32,
    total: u32,
    utilization: u32,
    blocker: Option<GpuBlocker>,
}
#[cfg(test)]
impl FromStr for Sample {
    type Err = eyre::Report;
    fn from_str(raw: &str) -> Result<Self> {
        let fields = raw
            .trim()
            .split(',')
            .map(|x| x.trim().parse::<u32>())
            .collect::<Result<Vec<_>, _>>()?;
        let [free, total, utilization] = fields[..] else {
            return Err(eyre!("Unexpected GPU telemetry"));
        };
        Self::checked(free, total, utilization, None)
    }
}

impl Sample {
    /// The isolated reference is visible to the host as WSL. Only its lease
    /// owner, after successful cold admission, can account for that context.
    pub(super) fn for_owner(mut self, live_reference: bool) -> Self {
        if live_reference && self.blocker == Some(GpuBlocker::Wsl) {
            self.blocker = None;
        }
        self
    }

    fn checked(
        free: u32,
        total: u32,
        utilization: u32,
        blocker: Option<GpuBlocker>,
    ) -> Result<Self> {
        ensure!(
            total > 0 && free <= total && utilization <= 100,
            "Unexpected GPU telemetry"
        );
        Ok(Self {
            free,
            total,
            utilization,
            blocker,
        })
    }

    pub(super) fn kandinsky(&self, component: Component, pending: u32) -> Result<Capacity> {
        Capacity::measured(
            component,
            self.free,
            self.total,
            self.utilization,
            pending,
            self.blocker,
        )
    }
    pub(super) fn budget(
        &self,
        variant: Variant,
        exporter: Exporter,
        pass: impl Into<GpuPass>,
        resident: Option<u32>,
        pending: u32,
    ) -> Result<GpuAdmission> {
        let pass = pass.into();
        let native_stage = pass.native();
        let replay = pass == GpuPass::ReferenceExport;
        let (peak, allowance) = if replay {
            ensure!(
                variant == Variant::Turbo && exporter == Exporter::Hybrid && self.total == 24_564,
                "Export replay requires the pinned Turbo Hybrid preset and qualified RTX 4090"
            );
            // Include the largest observed non-allocator allowance. The
            // original resident pool already covered every export byte.
            let (_, extra) = GpuAdmission::peaks(Variant::Turbo, Exporter::Voyager)?;
            (0, extra)
        } else if let Some(stage) = native_stage {
            ensure!(
                variant == Variant::Turbo && exporter == Exporter::Rust,
                "Invalid native CUDA settings"
            );
            ensure!(
                self.total == 24_564,
                "Native CUDA requires the qualified 24,564 MiB GPU"
            );
            let (_, allowance) = GpuAdmission::peaks(Variant::Turbo, Exporter::Hybrid)?;
            (stage.peak_mib(), allowance)
        } else {
            GpuAdmission::peaks(variant, exporter)?
        };
        let export_cap = replay.then_some(GpuAdmission::EXPORT_CAP_MIB);
        let export_peak_incremental_mib = replay.then_some(GpuAdmission::EXPORT_DELTA_MIB);
        let allocator_ceiling_mib = native_stage.map(NativeStage::ceiling_mib).or(export_cap);
        let allocator_budget_mib = native_stage.map(NativeStage::budget_mib).or(export_cap);
        let budget = allocator_budget_mib.unwrap_or(peak);
        ensure!(
            allocator_ceiling_mib.is_none_or(|cap| cap
                >= peak.max(export_peak_incremental_mib.unwrap_or_default())
                && cap <= budget),
            "Unqualified native GPU budget"
        );
        // Only credit memory currently reserved by this exact worker, never
        // other processes or a driver-wide difference between two samples.
        let setup = if resident.is_none() {
            GpuAdmission::SETUP_MIB
        } else {
            0
        };
        let credit = resident
            .unwrap_or_default()
            .min(allocator_ceiling_mib.unwrap_or(peak))
            .min(self.total - self.free);
        let safety = GpuAdmission::SAFETY_MIB;
        let needed = (budget - credit + setup + allowance + safety)
            .checked_add(pending)
            .ok_or_else(|| eyre!("GPU reservations exceed capacity"))?;
        let reason = (self.free < needed).then(|| {
            let name = if replay {
                format!(
                    "captured Hybrid export (allocated rise {} MiB)",
                    GpuAdmission::EXPORT_DELTA_MIB
                )
            } else {
                native_stage.map_or_else(|| exporter.name().to_owned(), |s| format!("CUDA {s:?}"))
            };
            let free = self.free;
            let model = variant.name();
            format!(
                "{model} / {name} needs {needed} MiB free. PyTorch peak {peak}, \
                 allocator budget {budget}, setup {setup}, extra device allowance {allowance}, \
                 own resident credit {credit}, pending {pending}, safety {safety} MiB. \
                 Available {free} MiB"
            )
        });
        let reason = match (self.blocker, reason) {
            (Some(blocker), Some(memory)) => Some(format!("{blocker}. {memory}")),
            (Some(blocker), None) => Some(blocker.to_string()),
            (None, reason) => reason,
        };
        Ok(GpuAdmission {
            variant,
            exporter,
            native_stage,
            export_peak_incremental_mib,
            torch_peak_reserved_mib: peak,
            allocator_ceiling_mib,
            allocator_budget_mib,
            setup_allowance_mib: setup,
            non_torch_allowance_mib: allowance,
            resident_credit_mib: credit,
            pending_mib: pending,
            safety_mib: safety,
            required_free_mib: needed,
            free_mib: self.free,
            total_mib: self.total,
            utilization_percent: self.utilization,
            eligible: reason.is_none(),
            reason,
        })
    }
    pub(super) fn record(&self, pending: u32, board: &mut GpuBoardSamples) -> Result<()> {
        board.record(self.total, self.free, pending)
    }
    pub(super) fn reserve(&self, pending: u32) -> Result<()> {
        if let Some(blocker) = self.blocker {
            return Err(eyre!("{blocker}"));
        }
        let reserve = GpuAdmission::SAFETY_MIB
            .checked_add(pending)
            .ok_or_else(|| eyre!("GPU reservations exceed capacity"))?;
        ensure!(
            self.free >= reserve,
            "GPU under pressure, only {} MiB free. Releasing Mesh to preserve {reserve} MiB",
            self.free
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_budget_is_specific_to_the_captured_hybrid_export() -> Result<()> {
        let board = "7717,24564,15".parse::<Sample>()?;
        let replay = GpuPass::ReferenceExport;
        let cold = board.budget(Variant::Turbo, Exporter::Hybrid, replay, None, 0)?;
        assert!(cold.eligible);
        assert_eq!(cold.required_free_mib, 7717);
        assert_eq!(cold.export_peak_incremental_mib, Some(1075));
        assert_eq!(cold.allocator_ceiling_mib, Some(3072));
        assert_eq!(cold.safety_mib, 2048);
        assert!(
            !board
                .budget(Variant::Turbo, Exporter::Hybrid, replay, None, 1)?
                .eligible
        );
        assert!(
            !board
                .budget(Variant::Turbo, Exporter::Hybrid, None, None, 0)?
                .eligible
        );
        let _ = board
            .budget(Variant::Stock, Exporter::Hybrid, replay, None, 0)
            .unwrap_err();
        let _ = board
            .budget(Variant::Turbo, Exporter::Rust, replay, None, 0)
            .unwrap_err();
        let resident = board.budget(Variant::Turbo, Exporter::Hybrid, replay, Some(512), 0)?;
        assert_eq!(resident.required_free_mib, 7717 - 1662 - 512);
        Ok(())
    }
    #[test]
    fn native_pass_admission_preserves_the_reserve_and_reference_limits() -> Result<()> {
        let snapshot = "10645,24564,91".parse::<Sample>()?;
        let inspect = |stage, credit, pending| {
            snapshot.budget(Variant::Turbo, Exporter::Rust, Some(stage), credit, pending)
        };
        for (stage, measured, cap) in [
            (NativeStage::Dino, 1626, 2304),
            (NativeStage::Structure, 3196, 4096),
            (NativeStage::DecodeStructure, 580, 1024),
            (NativeStage::Shape512, 2906, 4096),
            (NativeStage::DecodeCascade, 1578, 2304),
            (NativeStage::Shape1024, 3704, 5120),
            (NativeStage::DecodeSurface, 3138, 4352),
            (NativeStage::Texture, 3700, 5120),
            (NativeStage::DecodeTexture, 3134, 4352),
            (NativeStage::Pipeline, 3704, 5120),
        ] {
            let report = inspect(stage, None, 0)?;
            let budget = if stage == NativeStage::Structure {
                4352
            } else {
                cap
            };
            assert_eq!(report.allocator_budget_mib, Some(budget));
            assert_eq!(report.required_free_mib, budget + 3742);
            assert!(
                measured <= cap && cap <= budget && budget <= NativeStage::Pipeline.budget_mib()
            );
            assert_eq!(inspect(stage, Some(u32::MAX), 0)?.resident_credit_mib, cap);
            assert_eq!(report.torch_peak_reserved_mib, measured);
            assert_eq!(report.allocator_ceiling_mib, Some(cap));
            assert_eq!(report.safety_mib, 2048);
            assert!(report.eligible);
            assert!(NativeStage::Pipeline.ceiling_mib() >= stage.ceiling_mib());
            let headroom = snapshot.free - report.required_free_mib;
            assert!(inspect(stage, None, headroom)?.eligible);
            let shortage = inspect(stage, None, headroom + 1)?;
            assert!(!shortage.eligible);
            assert_eq!(shortage.required_free_mib, snapshot.free + 1);
            assert_eq!(
                inspect(stage, Some(300), 0)?.required_free_mib,
                budget + 2080 - 300
            );
        }
        assert!(
            !snapshot
                .budget(Variant::Turbo, Exporter::Hybrid, None, None, 0)?
                .eligible
        );
        let _ = snapshot
            .budget(
                Variant::Stock,
                Exporter::Rust,
                Some(NativeStage::Structure),
                None,
                0,
            )
            .unwrap_err();
        let _ = snapshot
            .budget(
                Variant::Turbo,
                Exporter::Hybrid,
                Some(NativeStage::Dino),
                None,
                0,
            )
            .unwrap_err();
        Ok(())
    }
    #[test]
    fn telemetry_and_reservations_fail_closed() {
        for input in [
            "",
            "error",
            "20480,24576,N/A",
            "20480,24576,0\n20480,24576,0",
            "6,5,0",
            "0,0,0",
            "1,9,101",
        ] {
            let _ = input.parse::<Sample>().unwrap_err();
        }
        let sample = "21500,24576,99".parse::<Sample>().unwrap();
        let _ = sample
            .budget(Variant::Turbo, Exporter::Rust, None, None, 0)
            .unwrap_err();
        let _ = sample
            .budget(Variant::Turbo, Exporter::Hybrid, None, None, u32::MAX)
            .unwrap_err();
        assert!(sample.reserve(u32::MAX).is_err());
        assert!(
            "3071,24576,0"
                .parse::<Sample>()
                .unwrap()
                .reserve(1024)
                .is_err()
        );
        "3072,24576,99"
            .parse::<Sample>()
            .unwrap()
            .reserve(1024)
            .unwrap();
    }
    #[test]
    fn eligibility_depends_on_increment_and_reservations() -> Result<()> {
        let current = "10645,24564,9".parse::<Sample>()?;
        let report = current.budget(Variant::Turbo, Exporter::Hybrid, None, None, 0)?;
        assert_eq!(report.required_free_mib, 20_294);
        assert!(!report.eligible);
        assert!(report.reason.unwrap().contains("10645"));
        let warm = current.budget(Variant::Turbo, Exporter::Hybrid, None, Some(10_000), 0)?;
        assert!(warm.eligible);
        assert_eq!(warm.required_free_mib, 8_632);
        // 3,500 MiB desktop plus this worker's 1,000 MiB setup and full
        // 16,552 MiB allocator reservation. Neither allocation is charged twice.
        let running = "3512,24564,99".parse::<Sample>()?;
        let active = running.budget(Variant::Turbo, Exporter::Hybrid, None, Some(16_552), 0)?;
        assert_eq!(active.setup_allowance_mib, 0);
        assert_eq!(active.required_free_mib, 2080);
        assert!(active.eligible);
        assert!(
            !running
                .budget(Variant::Turbo, Exporter::Hybrid, None, Some(16_552), 1433)?
                .eligible
        );
        assert!(
            !current
                .budget(Variant::Turbo, Exporter::Hybrid, None, Some(10_000), 2014)?
                .eligible
        );
        let big = "20294,49152,70".parse::<Sample>()?;
        assert!(
            big.budget(Variant::Turbo, Exporter::Hybrid, None, None, 0)?
                .eligible
        );
        assert!(
            !big.budget(Variant::Turbo, Exporter::Hybrid, None, None, 1)?
                .eligible
        );
        assert!(
            !big.budget(Variant::Stock, Exporter::Hybrid, None, None, 0)?
                .eligible
        );
        assert_eq!(
            big.budget(Variant::Stock, Exporter::Voyager, None, None, 0)?
                .required_free_mib,
            21_263
        );
        let empty = "24564,24564,0".parse::<Sample>()?;
        assert_eq!(
            empty
                .budget(Variant::Turbo, Exporter::Native, None, Some(u32::MAX), 0)?
                .resident_credit_mib,
            0
        );
        Ok(())
    }
}
