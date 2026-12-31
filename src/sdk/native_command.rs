use eyre::Result;
use eyre::ensure;
#[cfg(windows)]
use std::env;
use std::env::consts::EXE_SUFFIX;
#[cfg(windows)]
use std::fs;
#[cfg(windows)]
use std::iter::once;
use std::path::Path;
#[cfg(windows)]
use std::path::PathBuf;
use std::process::Command;

/// Child-local only. TRELLIS workers delegate GPU work to a second process.
/// Kandinsky has an explicit guarded device session in the worker itself.
pub(crate) const CUDA_ENVIRONMENT: [(&str, &str); 4] = [
    ("CUDA_VISIBLE_DEVICES", "0"),
    ("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
    ("NVIDIA_TF32_OVERRIDE", "0"),
    ("PYTORCH_ALLOC_CONF", "per_process_memory_fraction:0.5"),
];

/// Build the child environment only after an explicit native worker selection. GUI
/// and SDK callers never load a DLL, invoke Python or modify their own PATH.
pub(crate) fn native_command(exe: &Path) -> Result<Command> {
    let binary = if cfg!(feature = "native-encoder") {
        exe.to_owned()
    } else {
        exe.with_file_name(format!("teamy-mesh-native{EXE_SUFFIX}"))
    };
    ensure!(
        binary.is_absolute() && binary.is_file(),
        "Build teamy-mesh-native beside the desktop executable first"
    );
    let mut command = Command::new(binary);
    #[cfg(windows)]
    configure_windows(&mut command)?;
    command
        .env_remove("TEAMY_MESH_CUDA_JOB")
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1");
    Ok(command)
}

#[cfg(windows)]
fn configure_windows(command: &mut Command) -> Result<()> {
    let root = env::var_os("LIBTORCH")
        .map(PathBuf::from)
        .or_else(|| {
            let programming = Path::new(env!("CARGO_MANIFEST_DIR")).parent()?.parent()?;
            Some(
                programming
                    .join("Caches")
                    .join("teamy-tts-libtorch-2.11.0-cu128")
                    .join("libtorch"),
            )
        })
        .ok_or_else(|| eyre::eyre!("Set LIBTORCH to a local LibTorch 2.11.0 distribution"))?;
    let lib = root.join("lib");
    let version = root.join("build-version");
    ensure!(
        root.is_absolute()
            && lib.join("torch_cpu.dll").is_file()
            && lib.join("torch.dll").is_file()
            && version.metadata().is_ok_and(|meta| meta.len() <= 128)
            && fs::read_to_string(&version)
                .is_ok_and(|value| value.trim().split('+').next() == Some("2.11.0")),
        "Set LIBTORCH to the approved LibTorch 2.11.0 folder"
    );
    let paths = env::var_os("PATH").unwrap_or_default();
    command.env("LIBTORCH", &root).env(
        "PATH",
        env::join_paths(once(lib).chain(env::split_paths(&paths)))?,
    );
    Ok(())
}
