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
    Native(Box<NativeRuntime>),
    #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
    Kandinsky(Client),
}

impl Engine {
    pub(super) fn discover(
        client: &Client,
        backend: Backend,
        cancel: &CancellationScope,
    ) -> Result<Option<Self>> {
        match backend {
            Backend::Inspect => Ok(None),
            #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
            Backend::NativeKandinsky => {
                use crate::model::native::check_environment;
                use crate::sdk::ModelProfile;
                use crate::sdk::Settings;
                cancel.bail_if_cancelled()?;
                check_environment()?;
                client.configuration()?.validate_generation(Settings {
                    profile: ModelProfile::Kandinsky3d,
                    ..Settings::default()
                })?;
                Ok(Some(Self::Kandinsky(client.clone())))
            }
            #[cfg(not(all(feature = "native-encoder", mesh_cuda_warp)))]
            Backend::NativeKandinsky => {
                eyre::bail!("Use teamy-mesh-native with the optional CUDA kernels for Kandinsky3D");
            }
            Backend::Reference => Ok(Some(Self::Reference(Box::new(Runtime::discover(
                client, cancel,
            )?)))),
            #[cfg(feature = "native-encoder")]
            Backend::NativeCpu
            | Backend::NativeCuda
            | Backend::NativeCudaFull
            | Backend::NativeCudaBf16
            | Backend::NativeCudaBf16Vae
            | Backend::NativeCudaSession => Ok(Some(Self::Native(Box::new(
                NativeRuntime::discover(client, backend, cancel)?,
            )))),
            #[cfg(not(feature = "native-encoder"))]
            Backend::NativeCpu
            | Backend::NativeCuda
            | Backend::NativeCudaFull
            | Backend::NativeCudaBf16
            | Backend::NativeCudaBf16Vae
            | Backend::NativeCudaSession => {
                eyre::bail!(
                    "Start native workers with the optional teamy-mesh-native executable and scripts/Use-MeshTorch.ps1"
                );
            }
        }
    }
    pub(super) fn loaded(&self) -> Option<Variant> {
        match self {
            Self::Reference(runtime) => runtime.loaded(),
            #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
            Self::Kandinsky(_) => None,
            #[cfg(feature = "native-encoder")]
            Self::Native(runtime) => runtime.loaded(),
        }
    }
    pub(super) fn unconfirmed(&self) -> Option<&str> {
        match self {
            Self::Reference(runtime) => runtime.unconfirmed(),
            #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
            Self::Kandinsky(_) => None,
            #[cfg(feature = "native-encoder")]
            Self::Native(_) => None,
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
            #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
            Self::Kandinsky(_) => Ok(()),
            #[cfg(feature = "native-encoder")]
            Self::Native(runtime) => {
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
            #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
            Self::Kandinsky(client) => {
                super::kandinsky::generate(client, spec, source, reporter, cancel)
            }
            #[cfg(feature = "native-encoder")]
            Self::Native(runtime) => runtime.generate(spec, source, reporter, cancel),
        }
    }
    pub(super) fn shutdown(&mut self) -> Result<()> {
        match self {
            Self::Reference(runtime) => runtime.shutdown(),
            #[cfg(all(feature = "native-encoder", mesh_cuda_warp))]
            Self::Kandinsky(_) => Ok(()),
            #[cfg(feature = "native-encoder")]
            Self::Native(runtime) => {
                runtime.release();
                Ok(())
            }
        }
    }
}
