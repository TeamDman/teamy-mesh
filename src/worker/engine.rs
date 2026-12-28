use super::Artifact;
use super::Reporter;
#[cfg(feature = "native-encoder")]
use crate::model::native::NativeRuntime;
use crate::reference::Runtime;
#[cfg(feature = "native-encoder")]
use crate::reference::game_check;
use crate::sdk::Backend;
use crate::sdk::Client;
use crate::sdk::JobSpec;
use crate::sdk::Variant;
use eyre::Result;
use std::time::Duration;
use teamy_cancellation::CancellationScope;

/// An explicit worker selection. No implicit failover to the GPU or to Python.
pub(super) enum Engine {
    Reference(Box<Runtime>),
    #[cfg(feature = "native-encoder")]
    Cpu(Box<NativeRuntime>),
}

impl Engine {
    pub(super) fn discover(
        client: &Client,
        backend: Backend,
        cancel: &CancellationScope,
    ) -> Result<Option<Self>> {
        match backend {
            Backend::Inspect => Ok(None),
            Backend::Reference => Ok(Some(Self::Reference(Box::new(Runtime::discover(
                client, cancel,
            )?)))),
            #[cfg(feature = "native-encoder")]
            Backend::NativeCpu => Ok(Some(Self::Cpu(Box::new(NativeRuntime::discover(
                client, cancel,
            )?)))),
            #[cfg(not(feature = "native-encoder"))]
            Backend::NativeCpu => {
                eyre::bail!(
                    "Start native-cpu with the optional teamy-mesh-native executable and scripts/Use-MeshTorch.ps1"
                );
            }
        }
    }
    pub(super) fn loaded(&self) -> Option<Variant> {
        match self {
            Self::Reference(runtime) => runtime.loaded(),
            #[cfg(feature = "native-encoder")]
            Self::Cpu(runtime) => runtime.loaded(),
        }
    }
    pub(super) fn unconfirmed(&self) -> Option<&str> {
        match self {
            Self::Reference(runtime) => runtime.unconfirmed(),
            #[cfg(feature = "native-encoder")]
            Self::Cpu(_) => None,
        }
    }
    pub(super) fn idle(
        &mut self,
        elapsed: Duration,
        seconds: u64,
        cancel: &CancellationScope,
    ) -> Result<()> {
        match self {
            Self::Reference(runtime) => runtime.idle(elapsed, seconds, cancel),
            #[cfg(feature = "native-encoder")]
            Self::Cpu(runtime) => {
                if runtime.loaded().is_some()
                    && (game_check().is_err()
                        || (seconds > 0 && elapsed >= Duration::from_secs(seconds)))
                {
                    runtime.release();
                }
                Ok(())
            }
        }
    }
    #[cfg_attr(
        not(feature = "native-encoder"),
        expect(
            clippy::needless_pass_by_value,
            reason = "The optional CPU engine consumes the staged source without a second allocation"
        )
    )]
    pub(super) fn generate(
        &mut self,
        spec: &JobSpec,
        source: Vec<u8>,
        reporter: &Reporter,
        cancel: &CancellationScope,
    ) -> Result<Artifact> {
        match self {
            Self::Reference(runtime) => runtime.generate(spec, &source, reporter, cancel),
            #[cfg(feature = "native-encoder")]
            Self::Cpu(runtime) => runtime.generate(spec, source, reporter, cancel),
        }
    }
    pub(super) fn shutdown(&mut self) -> Result<()> {
        match self {
            Self::Reference(runtime) => runtime.shutdown(),
            #[cfg(feature = "native-encoder")]
            Self::Cpu(runtime) => {
                runtime.release();
                Ok(())
            }
        }
    }
}
