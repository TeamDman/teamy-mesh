use crate::sdk::Exporter;
use crate::sdk::GpuAdmission;
use crate::sdk::GpuBoardSamples;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::str::FromStr;

/// A contemporaneous board reading, including other processes and the desktop.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Sample {
    free: u32,
    total: u32,
    utilization: u32,
}
impl FromStr for Sample {
    type Err = eyre::Report;
    fn from_str(raw: &str) -> Result<Self> {
        let fields = raw
            .trim()
            .split(',')
            .map(|x| x.trim().parse::<u32>())
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(
            fields.len() == 3 && fields[1] > 0 && fields[0] <= fields[1] && fields[2] <= 100,
            "Unexpected GPU telemetry"
        );
        Ok(Self {
            free: fields[0],
            total: fields[1],
            utilization: fields[2],
        })
    }
}

impl Sample {
    pub(super) fn budget(
        &self,
        variant: Variant,
        exporter: Exporter,
        resident: Option<u32>,
        pending: u32,
    ) -> Result<GpuAdmission> {
        let (peak, allowance) = GpuAdmission::peaks(variant, exporter)?;
        // Only credit memory currently reserved by this exact worker, never
        // other processes or a driver-wide difference between two samples.
        let setup = if resident.is_none() {
            GpuAdmission::SETUP_MIB
        } else {
            0
        };
        let credit = resident
            .unwrap_or_default()
            .min(peak)
            .min(self.total - self.free);
        let safety = GpuAdmission::SAFETY_MIB;
        let needed = (peak - credit + setup + allowance + safety)
            .checked_add(pending)
            .ok_or_else(|| eyre!("GPU reservations exceed capacity"))?;
        let reason = (self.free < needed).then(|| format!(
            "{} / {} needs {needed} MiB free. PyTorch peak {peak}, setup {setup}, exporter allowance {allowance}, own resident credit {credit}, pending {pending}, safety {safety} MiB. Available {} MiB",
            variant.name(),exporter.name(),self.free));
        Ok(GpuAdmission {
            variant,
            exporter,
            torch_peak_reserved_mib: peak,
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
            .budget(Variant::Turbo, Exporter::Rust, None, 0)
            .unwrap_err();
        let _ = sample
            .budget(Variant::Turbo, Exporter::Hybrid, None, u32::MAX)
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
        let report = current.budget(Variant::Turbo, Exporter::Hybrid, None, 0)?;
        assert_eq!(report.required_free_mib, 20_294);
        assert!(!report.eligible);
        assert!(report.reason.unwrap().contains("10645"));
        let warm = current.budget(Variant::Turbo, Exporter::Hybrid, Some(10_000), 0)?;
        assert!(warm.eligible);
        assert_eq!(warm.required_free_mib, 8_632);
        // 3,500 MiB desktop plus this worker's 1,000 MiB setup and full
        // 16,552 MiB allocator reservation. Neither allocation is charged twice.
        let running = "3512,24564,99".parse::<Sample>()?;
        let active = running.budget(Variant::Turbo, Exporter::Hybrid, Some(16_552), 0)?;
        assert_eq!(active.setup_allowance_mib, 0);
        assert_eq!(active.required_free_mib, 2080);
        assert!(active.eligible);
        assert!(
            !running
                .budget(Variant::Turbo, Exporter::Hybrid, Some(16_552), 1433)?
                .eligible
        );
        assert!(
            !current
                .budget(Variant::Turbo, Exporter::Hybrid, Some(10_000), 2014)?
                .eligible
        );
        let big = "20294,49152,70".parse::<Sample>()?;
        assert!(
            big.budget(Variant::Turbo, Exporter::Hybrid, None, 0)?
                .eligible
        );
        assert!(
            !big.budget(Variant::Turbo, Exporter::Hybrid, None, 1)?
                .eligible
        );
        assert!(
            !big.budget(Variant::Stock, Exporter::Hybrid, None, 0)?
                .eligible
        );
        assert_eq!(
            big.budget(Variant::Stock, Exporter::Voyager, None, 0)?
                .required_free_mib,
            21_263
        );
        let empty = "24564,24564,0".parse::<Sample>()?;
        assert_eq!(
            empty
                .budget(Variant::Turbo, Exporter::Native, Some(u32::MAX), 0)?
                .resident_credit_mib,
            0
        );
        Ok(())
    }
}
