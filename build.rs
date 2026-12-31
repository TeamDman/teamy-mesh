#[path = "resources/icon_file.rs"]
mod icon_file;
#[path = "resources/mark.rs"]
mod mark;
use std::env;
use std::fmt::Arguments;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

fn main() -> Result<(), String> {
    add_build_script_inputs();
    configure_accelerator()?;
    add_exe_resources()?;
    add_git_metadata();
    add_build_timestamp()?;
    Ok(())
}

/// Use the same pinned libraries as torch-sys. Native CUDA also requires
/// local CUDA headers for its allocator limit. Only the experimental
/// warp diagnostics opt into compiling a device image.
fn configure_accelerator() -> Result<(), String> {
    cargo_instruction(format_args!("rustc-check-cfg=cfg(mesh_cuda_sdk)"));
    cargo_instruction(format_args!("rustc-check-cfg=cfg(mesh_cuda_warp)"));
    if env::var_os("CARGO_FEATURE_NATIVE_ENCODER").is_none() {
        return Ok(());
    }
    cargo_instruction(format_args!("rerun-if-env-changed=LIBTORCH"));
    cargo_instruction(format_args!("rerun-if-env-changed=TEAMY_MESH_BUILD_WARP"));
    let warp = match env::var("TEAMY_MESH_BUILD_WARP").as_deref() {
        Ok("1") => true,
        Ok("0") | Err(env::VarError::NotPresent) => false,
        _ => return Err("TEAMY_MESH_BUILD_WARP accepts only 1 or 0".to_owned()),
    };
    let mut enabled = false;
    let libtorch = env::var_os("LIBTORCH").ok_or("Set LIBTORCH. See scripts/Use-MeshTorch.ps1")?;
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .include(Path::new(&libtorch).join("include"))
        .file("src/model/native/accelerator.cpp")
        .warnings(false)
        .debug(false);
    if build.get_compiler().is_like_msvc() {
        let version = Path::new(&libtorch).join("build-version");
        cargo_instruction(format_args!("rerun-if-changed={}", version.display()));
        cargo_instruction(format_args!("rerun-if-env-changed=CUDA_PATH"));
        if let Some(sdk) = env::var_os("CUDA_PATH").map(PathBuf::from)
            && sdk.is_absolute()
            && sdk.join("include/cuda_runtime_api.h").is_file()
            && fs::read_to_string(version).is_ok_and(|v| v.trim() == "2.11.0+cu128")
        {
            build
                .define("MESH_CUDA_SDK", None)
                .include(sdk.join("include"));
            cargo_instruction(format_args!("rustc-cfg=mesh_cuda_sdk"));
            cargo_instruction(format_args!("rustc-link-lib=dylib=c10_cuda"));
            cargo_instruction(format_args!("rustc-link-lib=dylib=torch_cuda"));
            if warp {
                compile_warp(&sdk, build.get_compiler().path())?;
                build.file("src/model/native/warp_driver.cpp");
                cargo_instruction(format_args!("rustc-cfg=mesh_cuda_warp"));
                enabled = true;
            }
        }
        build
            .flag("/std:c++17")
            .flag("/EHsc")
            .flag("/Zc:__cplusplus")
            .flag("/bigobj");
    } else {
        build.flag("-std=c++17");
    }
    if warp && !enabled {
        return Err(
            "The optional attention kernel needs MSVC, CUDA_PATH and LibTorch 2.11.0+cu128"
                .to_owned(),
        );
    }
    build
        .try_compile("teamy_mesh_accelerator")
        .map_err(|e| e.to_string())
}

fn compile_warp(sdk: &Path, compiler: &Path) -> Result<(), String> {
    let source = "src/model/native/warp_attention.cu";
    let nvcc = sdk.join("bin/nvcc.exe");
    let folder = PathBuf::from(env::var_os("OUT_DIR").ok_or("Missing OUT_DIR")?);
    let host = compiler.parent().ok_or("Missing compiler directory")?;
    cargo_instruction(format_args!("rerun-if-changed={source}"));
    cargo_instruction(format_args!(
        "rerun-if-changed=src/model/native/kandinsky/field.cuh"
    ));
    cargo_instruction(format_args!(
        "rerun-if-changed=src/model/native/kandinsky/coarse_tree.cuh"
    ));
    cargo_instruction(format_args!(
        "rerun-if-changed=src/model/native/kandinsky/convolution.cuh"
    ));
    cargo_instruction(format_args!(
        "rerun-if-changed=src/model/native/kandinsky/orientation.cuh"
    ));
    cargo_instruction(format_args!(
        "rerun-if-changed=src/model/native/kandinsky/reduction.cuh"
    ));
    cargo_instruction(format_args!(
        "rerun-if-changed=src/model/native/kandinsky/anchors.cuh"
    ));
    cargo_instruction(format_args!(
        "rerun-if-changed=src/model/native/kandinsky/marching.cuh"
    ));
    cargo_instruction(format_args!(
        "rerun-if-changed=src/model/native/kandinsky/grid.cuh"
    ));
    cargo_instruction(format_args!(
        "rerun-if-changed=src/model/native/kandinsky/rows.cuh"
    ));
    cargo_instruction(format_args!(
        "rerun-if-changed=src/model/native/warp_driver.cpp"
    ));
    cargo_instruction(format_args!("rerun-if-changed={}", nvcc.display()));
    if !nvcc.is_file() || !host.is_absolute() || !host.join("cl.exe").is_file() {
        return Err("Select the installed CUDA compiler and x64 MSVC host compiler".to_owned());
    }
    let status = Command::new(nvcc)
        .args([
            "--cubin",
            "--gpu-architecture=sm_89",
            "--std=c++17",
            "--compiler-bindir",
        ])
        .arg(host)
        .args(["--threads", "1", "-o"])
        .arg(folder.join("mesh-attention-sm89.cubin"))
        .arg(source)
        .status()
        .map_err(|err| format!("Compiling the optional attention kernel: {err}"))?;
    if !status.success() {
        return Err(format!(
            "Building the optional sm_89 attention kernel failed with {status}"
        ));
    }
    Ok(())
}

/// Cargo consumes these stdout instructions before the runtime logger exists.
#[expect(
    clippy::disallowed_macros,
    reason = "Build-script stdout is Cargo's instruction protocol, not runtime logging"
)]
fn cargo_instruction(instruction: Arguments<'_>) {
    println!("cargo:{instruction}");
}

/// Re-run the build script when normal binary inputs change so embedded build metadata stays fresh.
fn add_build_script_inputs() {
    cargo_instruction(format_args!("rerun-if-changed=build.rs"));
    cargo_instruction(format_args!("rerun-if-changed=Cargo.toml"));
    cargo_instruction(format_args!("rerun-if-changed=src"));
}

/// Embeds the Windows manifest and icon into binaries, examples, and tests.
fn add_exe_resources() -> Result<(), String> {
    cargo_instruction(format_args!("rerun-if-changed=resources"));

    icon_file::generate().map_err(|error| format!("generating Mesh icon: {error}"))?;
    embed_resource::compile_for_everything("resources/app.rc", embed_resource::NONE)
        .manifest_required()
        .map_err(|error| format!("failed to embed resources: {error}"))
}

/// In your code you can now access git metadata using
/// ```rust
/// let git_rev = option_env!("GIT_REVISION").unwrap_or("unknown");
/// ```
fn add_git_metadata() {
    add_git_metadata_inputs();

    // Try to get a short git revision; on failure, set to "unknown".
    let rev =
        git_output(&["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".to_string());
    let branch = git_output(&["branch", "--show-current"]).unwrap_or_else(|| {
        git_output(&["describe", "--tags", "--exact-match"])
            .unwrap_or_else(|| "detached".to_string())
    });
    // Never embed a local origin path or an authenticated remote URL.
    let repository = env::var("CARGO_PKG_REPOSITORY")
        .ok()
        .filter(|url| !url.is_empty())
        .unwrap_or_else(|| format!("{} (local)", env!("CARGO_PKG_NAME")));
    let dirty = match git_output_allow_empty(&["status", "--short", "--untracked-files=no"]) {
        Some(status) if status.is_empty() => "clean",
        Some(_) => "dirty",
        None => "unknown",
    };

    cargo_instruction(format_args!("rustc-env=GIT_REVISION={rev}"));
    cargo_instruction(format_args!("rustc-env=GIT_BRANCH={branch}"));
    cargo_instruction(format_args!("rustc-env=GIT_REPOSITORY_URL={repository}"));
    cargo_instruction(format_args!("rustc-env=GIT_WORKTREE_STATUS={dirty}"));
}

/// Re-run the build script when the current git metadata changes.
fn add_git_metadata_inputs() {
    if let Some(git_config_path) = git_output(&["rev-parse", "--git-path", "config"]) {
        cargo_instruction(format_args!("rerun-if-changed={git_config_path}"));
    }

    if let Some(head_path) = git_output(&["rev-parse", "--git-path", "HEAD"]) {
        cargo_instruction(format_args!("rerun-if-changed={head_path}"));
    }

    if let Some(index_path) = git_output(&["rev-parse", "--git-path", "index"])
        && Path::new(&index_path).is_file()
    {
        cargo_instruction(format_args!("rerun-if-changed={index_path}"));
    }

    if let Some(head_ref) = git_output(&["symbolic-ref", "--quiet", "HEAD"])
        && let Some(head_ref_path) = git_output(&["rev-parse", "--git-path", &head_ref])
    {
        let reference = Path::new(&head_ref_path);
        if let Some(watched) = reference.ancestors().find(|p| p.exists()) {
            cargo_instruction(format_args!("rerun-if-changed={}", watched.display()));
        }
    }
}

fn git_output(args: &[&str]) -> Option<String> {
    git_output_allow_empty(args).filter(|s| !s.is_empty())
}

fn git_output_allow_empty(args: &[&str]) -> Option<String> {
    Command::new("git")
        .args(args)
        .output()
        .ok()
        .and_then(|o| o.status.success().then_some(o.stdout))
        .and_then(|v| String::from_utf8(v).ok())
        .map(|s| s.trim().to_string())
}

/// Capture build time as a UTC instant so the runtime can render it in the user's local timezone.
fn add_build_timestamp() -> Result<(), String> {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| format!("system clock is before the Unix epoch: {error}"))?
        .as_secs();

    cargo_instruction(format_args!("rustc-env=BUILD_TIMESTAMP_UNIX={timestamp}"));
    Ok(())
}
