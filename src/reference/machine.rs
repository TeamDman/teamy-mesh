use super::launch::Launch;
use super::process::hidden;
use super::process::probe;
use super::request::CaptureMode;
use crate::json::Node;
use crate::sdk::Configuration;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet_value::Value;
use std::path::Path;
use std::process::Command;
use std::thread;
use std::time::Duration;
use teamy_cancellation::CancellationScope;

pub(super) const IMAGE: &str = "f9bcc7bf7b9bf2e6bfadb650b39e89d2e4fb3845ae041bd203dadfc598452c0f";

#[derive(Debug, Clone)]
pub(super) struct Machine {
    name: String,
}

fn mount(path: &Path, role: &str) -> Result<String> {
    let path = path.canonicalize()?;
    let p = path
        .to_str()
        .ok_or_else(|| eyre!("Weight path must be UTF-8"))?;
    let p = p.strip_prefix(r"\\?\").unwrap_or(p);
    ensure!(
        p.len() >= 4
            && p.as_bytes()[0].is_ascii_alphabetic()
            && p.as_bytes()[1..3] == *b":\\"
            && !p.contains([',', '\n', '\r', '"']),
        "Podman weights must be individual local-drive paths without commas"
    );
    Ok(format!(
        "--mount=type=bind,src=/mnt/{}/{},target=/weights/{role}.safetensors,ro",
        p[..1].to_ascii_lowercase(),
        p[3..].replace('\\', "/")
    ))
}
fn driver(raw: &str) -> Result<&str> {
    let dir = raw
        .trim()
        .strip_suffix("/libcuda.so.1.1")
        .ok_or_else(|| eyre!("No single NVIDIA WSL driver file"))?;
    let folder = dir
        .strip_prefix("/usr/lib/wsl/drivers/nv")
        .ok_or_else(|| eyre!("Unexpected WSL driver location"))?;
    let (prefix, digest) = folder
        .split_once(".inf_amd64_")
        .ok_or_else(|| eyre!("Unexpected WSL driver store"))?;
    ensure!(
        !prefix.is_empty()
            && prefix
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            && !digest.is_empty()
            && digest
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "Unexpected WSL driver name"
    );
    Ok(dir)
}
impl Machine {
    pub(super) fn discover(config: &Configuration, cancel: &CancellationScope) -> Result<Self> {
        config.check()?;
        let listing = probe(
            hidden(Command::new("podman").args(["machine", "list", "--format=json"])),
            cancel,
            Duration::from_secs(12),
        )?;
        let rows: Value = facet_json::from_str(&listing)?;
        let mut names = Vec::new();
        for row in rows.list()? {
            if !row.field("Running")?.boolean()? {
                continue;
            }
            let name = row.field("Name")?.string()?;
            let selected = if let Some(explicit) = &config.machine {
                name == explicit
            } else {
                row.field("Default")?.boolean()?
            };
            if selected {
                names.push(name);
            }
        }
        ensure!(
            names.len() == 1,
            "Select an already running rootless Podman WSL machine. Mesh never starts a VM"
        );
        let machine = Self {
            name: names[0].into(),
        };
        let rootless = probe(
            machine
                .command()
                .args(["info", "--format", "{{.Host.Security.Rootless}}"]),
            cancel,
            Duration::from_secs(15),
        )?;
        ensure!(rootless == "true", "Podman connection must be rootless");
        probe(
            machine.command().args(["image", "exists", IMAGE]),
            cancel,
            Duration::from_secs(12),
        )?;
        Ok(machine)
    }
    pub(super) fn command(&self) -> Command {
        let mut cmd = Command::new("podman");
        hidden(&mut cmd).args(["--connection", &self.name]);
        cmd
    }
    fn cuda_dir(&self, cancel: &CancellationScope) -> Result<String> {
        for attempt in 0..3 {
            let value = probe(
                hidden(Command::new("podman").args([
                    "machine",
                    "ssh",
                    &self.name,
                    "ls -d /usr/lib/wsl/drivers/nv*/libcuda.so.1.1",
                ])),
                cancel,
                Duration::from_secs(15),
            );
            match value {
                Ok(path) if !path.is_empty() => return Ok(driver(&path)?.to_owned()),
                Err(error) if attempt == 2 => return Err(error),
                Err(error) => tracing::debug!(%error,"Retrying WSL driver selection"),
                Ok(_) if attempt == 2 => break,
                Ok(_) => {}
            }
            for _ in 0..4 {
                cancel.bail_if_cancelled()?;
                thread::sleep(Duration::from_millis(100));
            }
        }
        Err(eyre!("No WSL NVIDIA driver"))
    }
    pub(super) fn launch(
        &self,
        name: &str,
        config: &Configuration,
        variant: Variant,
        launch: Launch,
        cancel: &CancellationScope,
    ) -> Result<Command> {
        if !launch.export_only() {
            config.validate(variant)?;
        }
        let driver = self.cuda_dir(cancel)?;
        let mut command = self.command();
        command.args([
            "run",
            "--rm",
            "-i",
            "--pull=never",
            "--network=none",
            "--http-proxy=false",
            "--read-only",
            "--cap-drop=all",
            "--security-opt=no-new-privileges",
            "--user=10001:10001",
            "--ulimit=core=0",
            "--pids-limit=256",
            "--cpus=3",
            if launch.export_only() {
                "--memory=12g"
            } else {
                "--memory=23g"
            },
            "--name",
            name,
            "--device=/dev/dxg",
            "--env=LD_LIBRARY_PATH=/usr/lib/wsl/lib",
        ]);
        for basename in [
            "nvidia-smi",
            "libdxcore.so",
            "libcuda.so.1",
            "libnvidia-ml.so.1",
        ] {
            let path = format!("/usr/lib/wsl/lib/{basename}");
            command.arg(format!("--mount=type=bind,src={path},target={path},ro"));
        }
        for basename in [
            "libcuda.so.1.1",
            "libnvidia-ml.so.1",
            "libnvdxgdmal.so.1",
            "nvcubins.bin",
            "libnvidia-ptxjitcompiler.so.1",
        ] {
            let path = format!("{driver}/{basename}");
            command.arg(format!("--mount=type=bind,src={path},target={path},ro"));
        }
        if let Launch::Inference(_) = launch {
            for role in ["shape", "texture", variant.name(), "dino"] {
                command.arg(mount(&config.selected(role), role)?);
            }
        } else {
            command.args([
                "--memory-swap=12g",
                "--timeout=900",
                "--env=OMP_NUM_THREADS=1",
                "--env=MKL_NUM_THREADS=1",
            ]);
        }
        let program = match launch {
            Launch::Inference(capture) => worker_program(capture),
            Launch::ExportOnly { partition } => export_program(partition),
        };
        command.args(["--entrypoint=python", IMAGE, "-u", "-c", &program]);
        Ok(command)
    }
}

fn export_program(partition: bool) -> String {
    [
        if partition {
            include_str!("../../reference/solid_observation.py")
        } else {
            ""
        },
        include_str!("../../reference/contour_observation.py"),
        include_str!("../../reference/contour_replay.py"),
        include_str!("../../reference/resident.py"),
    ]
    .join("\n")
}

/// Keep the Windows argument bounded. A resident worker receives no
/// observer code and each isolated run gets only the requested hooks.
fn worker_program(mode: Option<CaptureMode>) -> String {
    let adapter = include_str!("../../reference/resident.py");
    let Some(mode) = mode else {
        return adapter.to_owned();
    };
    let hooks = match mode {
        CaptureMode::Terminal => "",
        CaptureMode::Contour => include_str!("../../reference/contour_observation.py"),
        CaptureMode::Decoders => include_str!("../../reference/decoder_observation.py"),
        CaptureMode::DecoderLayers => include_str!("../../reference/decoder_layers.py"),
        CaptureMode::Structure | CaptureMode::Sparse | CaptureMode::Steps => {
            include_str!("../../reference/structure_operators.py")
        }
    };
    [
        hooks,
        include_str!("../../reference/caddy_trace.py"),
        adapter,
    ]
    .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dedicated_programs_keep_unrequested_hooks_out() {
        let plain = worker_program(None);
        assert!(!plain.contains("def validate_trace"));
        assert!(!plain.contains("def replay_contour("));
        let export = export_program(false);
        assert!(!export.contains("def solid_observer("));
        let graph = export_program(true);
        assert!(graph.contains("def solid_observer(") && graph.len() < 25000);
        assert!(export.contains("def replay_contour("));
        assert!(!export.contains("def caddy_capture("));
        assert!(export.contains(super::super::trace_set::PAYLOAD));
        assert!(export.len() < 25000);
        for mode in [
            CaptureMode::Terminal,
            CaptureMode::Structure,
            CaptureMode::Steps,
            CaptureMode::Sparse,
            CaptureMode::Decoders,
            CaptureMode::DecoderLayers,
            CaptureMode::Contour,
        ] {
            let worker = worker_program(Some(mode));
            assert_eq!(
                worker.contains("def contour_observer("),
                mode == CaptureMode::Contour
            );
            assert!(worker.contains("def validate_trace"));
            assert_eq!(
                worker.contains("def decoder_layers("),
                mode == CaptureMode::DecoderLayers
            );
            assert_eq!(
                worker.contains("def capture_surface("),
                mode == CaptureMode::Decoders
            );
            assert_eq!(
                worker.contains("def structure_operators("),
                matches!(
                    mode,
                    CaptureMode::Structure | CaptureMode::Sparse | CaptureMode::Steps
                )
            );
            assert!(worker.len() < 25000);
        }
    }
    #[test]
    fn validate_driver_mount() {
        let path = "/usr/lib/wsl/drivers/nvabc_12.inf_amd64_a34d4/libcuda.so.1.1";
        assert_eq!(
            driver(path).unwrap(),
            "/usr/lib/wsl/drivers/nvabc_12.inf_amd64_a34d4"
        );
        let _ = driver(&format!("{path}\n{path}")).unwrap_err();
        let _ = driver("/usr/lib/wsl/drivers/nv../../foo.inf_amd64_ab/libcuda.so.1.1").unwrap_err();
    }
}
