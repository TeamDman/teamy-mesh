use super::GridLimit;
#[cfg(any(test, feature = "native-encoder"))]
use crate::model::kandinsky::CapacityError;
use facet::Facet;

#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct JobError {
    pub code: String,
    pub message: String,
    pub retryable: bool,
    /// Present for a qualified sparse grid size failure. Older workers omit this field.
    #[facet(default, skip_serializing_if = Option::is_none)]
    pub grid_limit: Option<GridLimit>,
}
impl JobError {
    pub(crate) fn new(code: &str, message: impl Into<String>, retryable: bool) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            retryable,
            grid_limit: None,
        }
    }

    pub(crate) fn worker(error: &eyre::Report) -> Self {
        #[cfg(any(test, feature = "native-encoder"))]
        if let Some(reason) = error.downcast_ref::<CapacityError>() {
            return Self::new(reason.code(), format!("{error:#}"), true);
        }
        if let Some(limit) = error.downcast_ref::<GridLimit>() {
            return Self {
                code: "grid_limit".into(),
                message: limit.to_string(),
                retryable: false,
                grid_limit: Some(*limit),
            };
        }
        Self::new("worker", format!("{error:#}"), false)
    }
}

#[cfg(test)]
mod tests {
    use super::GridLimit;
    use super::JobError;
    use crate::model::Stage;

    #[test]
    fn temporary_capacity_failures_remain_retryable_after_wrapping() {
        use crate::model::kandinsky::CapacityError;
        use crate::sdk::GpuBlocker;
        for (error, code) in [
            (
                CapacityError::Host {
                    required_mib: 6144,
                    available_mib: 6136,
                },
                "host_capacity",
            ),
            (
                CapacityError::Device {
                    phase: "detail".into(),
                    required_mib: 16974,
                    available_mib: 12000,
                    utilization: Some(34),
                },
                "gpu_capacity",
            ),
        ] {
            let failure = JobError::worker(&eyre::Report::new(error).wrap_err("inference"));
            assert!(failure.retryable);
            assert_eq!(failure.code, code);
            assert!(failure.message.contains("MiB"));
            if code == "gpu_capacity" {
                assert!(failure.message.contains("34% utilization"));
                assert!(!failure.message.contains("cold start limit"));
            }
        }
        let busy = JobError::worker(&eyre::Report::new(CapacityError::Blocked(
            GpuBlocker::Compute,
        )));
        assert!(busy.retryable);
        assert_eq!(busy.code, "gpu_capacity");
        assert!(busy.message.contains("compute task"));
    }
    #[test]
    fn grid_diagnostic_survives_wrapped_worker_errors_and_old_records() -> eyre::Result<()> {
        let limit = GridLimit {
            stage: Stage::Shape1024,
            occupied: 13854,
            limit: 13422,
        };
        let report = eyre::Report::new(limit).wrap_err("native session");
        let failure = JobError::worker(&report);
        assert_eq!(failure.code, "grid_limit");
        assert!(!failure.retryable);
        let json = facet_json::to_string(&failure)?;
        let decoded: JobError = facet_json::from_str(&json)?;
        assert_eq!(decoded.grid_limit, Some(limit));
        assert_eq!(decoded, failure);
        let legacy: JobError =
            facet_json::from_str(r#"{"code":"worker","message":"other","retryable":false}"#)?;
        assert_eq!(legacy, JobError::worker(&eyre::eyre!("other")));
        assert!(!facet_json::to_string(&legacy)?.contains("grid_limit"));
        Ok(())
    }
}
