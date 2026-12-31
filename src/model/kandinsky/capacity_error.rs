//! Transient admission failures may be retried from the last durable step.
use crate::sdk::GpuBlocker;
use std::error::Error;
use std::fmt::Display;
use std::fmt::Formatter;
use std::fmt::Result;
#[derive(Debug)]
pub(crate) enum CapacityError {
    Blocked(GpuBlocker),
    Host {
        required_mib: u64,
        available_mib: u64,
    },
    Device {
        phase: String,
        required_mib: u32,
        available_mib: u32,
        utilization: Option<u32>,
    },
}

impl CapacityError {
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::Host { .. } => "host_capacity",
            Self::Device { .. } | Self::Blocked(_) => "gpu_capacity",
        }
    }
}
impl Display for CapacityError {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        match self {
            Self::Blocked(reason) => Display::fmt(reason, f),
            Self::Host {
                required_mib,
                available_mib,
            } => write!(
                f,
                "Kandinsky3D needs {required_mib} MiB free RAM and Windows commit including reserve. Available {available_mib} MiB"
            ),
            Self::Device {
                phase,
                required_mib,
                available_mib,
                utilization,
            } => {
                write!(
                    f,
                    "Kandinsky3D {phase} needs {required_mib} MiB free GPU memory including reserve. Available {available_mib} MiB"
                )?;
                if let Some(percent) = utilization {
                    write!(f, " at {percent}% utilization")?;
                }
                Ok(())
            }
        }
    }
}
impl Error for CapacityError {}
