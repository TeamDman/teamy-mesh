use super::diagnostic_tail::DiagnosticTail;
use super::event::Event;
use super::game_check;
use super::gpu_lease::GpuLease;
use super::launch::Launch;
use super::machine::Machine;
use super::process::probe;
use super::request::Request;
use super::trace_set::TraceSet;
use crate::sdk::Client;
use crate::sdk::Configuration;
use crate::sdk::GpuAdmission;
use crate::sdk::GpuStageMemory;
use crate::sdk::Settings;
use crate::sdk::Variant;
use crate::worker::Artifact;
use crate::worker::Reporter;
use eyre::Result;
use eyre::WrapErr;
use eyre::bail;
use eyre::ensure;
use eyre::eyre;
use std::fs::File;
use std::io::BufRead;
use std::io::BufReader;
use std::io::Read;
use std::io::Write;
use std::process::Child;
use std::process::ChildStdin;
use std::process::Stdio;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::mpsc::SyncSender;
use std::sync::mpsc::{self};
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;
use uuid::Uuid;

type Frame = Result<(Event, Vec<u8>)>;

pub(super) struct Session {
    machine: Machine,
    name: String,
    variant: Variant,
    launch: Launch,
    lease: GpuLease,
    _model: File,
    child: Child,
    diagnostic: DiagnosticTail,
    send: Option<SyncSender<Vec<u8>>>,
    frames: Receiver<Frame>,
    stopped: bool,
}

fn receive(input: impl Read, tx: &SyncSender<Frame>) -> Result<()> {
    let mut reader = BufReader::new(input);
    loop {
        let mut line = String::new();
        let read = (&mut reader).take(1024 * 1024).read_line(&mut line)?;
        ensure!(
            read > 0 && line.ends_with('\n'),
            "Reference worker closed its response stream"
        );
        let event: Event = facet_json::from_str(&line).wrap_err("Invalid worker event")?;
        ensure!(
            event
                .stages
                .values()
                .all(|value| value.is_finite() && *value >= 0.0),
            "Invalid reference timing"
        );
        ensure!(
            event.phase == "result" || event.phase == "caddy trace" || event.length.is_none(),
            "Unexpected payload for a stage event"
        );
        ensure!(
            event.gate_reserved_mib.is_none() || (event.phase != "result" && event.error.is_none()),
            "Unexpected GPU gate on a terminal event"
        );
        ensure!(
            event.gpu_stages.is_empty()
                || (event.phase == "result" && event.gpu_stages.iter().all(GpuStageMemory::valid)),
            "Invalid reference GPU stage memory"
        );
        let mut bytes = Vec::new();
        if let Some(part) = &event.trace_part {
            ensure!(
                event.phase == "caddy trace"
                    && event.gate_reserved_mib.is_none()
                    && event.error.is_none()
                    && event.worker_ms.is_none()
                    && event.warm.is_none()
                    && event.stages.is_empty(),
                "Invalid trace metadata"
            );
            part.check_frame(event.length)?;
            bytes.try_reserve_exact(part.size)?;
            bytes.resize(part.size, 0);
            reader.read_exact(&mut bytes)?;
        } else if event.phase == "caddy trace" {
            bail!("Missing caddy trace descriptor");
        } else if event.phase == "result" {
            let length = event.length.ok_or_else(|| eyre!("Missing output length"))?;
            ensure!(
                (28..=512 * 1024 * 1024).contains(&length),
                "Invalid worker GLB length (28 bytes to 512 MiB)"
            );
            bytes.try_reserve_exact(length)?;
            bytes.resize(length, 0);
            reader.read_exact(&mut bytes)?;
        }
        if tx.send(Ok((event, bytes))).is_err() {
            return Ok(());
        }
    }
}
fn write_input(mut stdin: ChildStdin, requests: &Receiver<Vec<u8>>) -> Result<()> {
    while let Ok(frame) = requests.recv() {
        stdin.write_all(&frame)?;
        stdin.flush()?;
    }
    Ok(())
}

impl Session {
    pub(super) fn start(
        client: &Client,
        machine: &Machine,
        config: &Configuration,
        settings: Settings,
        launch: Launch,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        game_check()?;
        let model = client.model_lease()?;
        let variant = settings.variant;
        let name = format!("teamy-mesh-{}", Uuid::new_v4().simple());
        let mut command = machine.launch(&name, config, variant, launch, cancel)?;
        let lease = GpuLease::acquire(client, settings, launch.pass(), cancel)?;
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .wrap_err("Starting isolated Podman reference")?;
        let stdin = child.stdin.take().ok_or_else(|| eyre!("No worker stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| eyre!("No worker stdout"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| eyre!("No worker diagnostics"))?;
        let diagnostic = DiagnosticTail::default();
        let reader = diagnostic.clone();
        thread::spawn(move || reader.pump(stderr));
        let (send, requests) = mpsc::sync_channel(1);
        let (tx, frames) = mpsc::sync_channel(1);
        let e = tx.clone();
        thread::spawn(move || {
            if let Err(error) = write_input(stdin, &requests) {
                drop(e.send(Err(error)));
            }
        });
        thread::spawn(move || {
            if let Err(error) = receive(stdout, &tx) {
                drop(tx.send(Err(error)));
            }
        });
        Ok(Self {
            machine: machine.clone(),
            name,
            variant,
            launch,
            lease,
            _model: model,
            child,
            diagnostic,
            send: Some(send),
            frames,
            stopped: false,
        })
    }
    pub(super) const fn variant(&self) -> Variant {
        self.variant
    }
    pub(super) fn monitor(&mut self, cancel: &CancellationScope) -> Result<()> {
        self.lease.monitor(cancel)?;
        if let Some(status) = self.child.try_wait()? {
            bail!("Reference exited {status}. {}", self.diagnostic.message());
        }
        Ok(())
    }

    pub(super) fn run(
        &mut self,
        settings: Settings,
        source: &[u8],
        reporter: &Reporter,
        cancel: &CancellationScope,
    ) -> Result<Artifact> {
        self.exchange(settings, source, |name| reporter.stage(name), None, cancel)
    }

    pub(super) fn exchange(
        &mut self,
        settings: Settings,
        source: &[u8],
        mut progress: impl FnMut(&str) -> Result<()>,
        mut capture: Option<&mut TraceSet>,
        cancel: &CancellationScope,
    ) -> Result<Artifact> {
        self.lease.monitor(cancel)?;
        ensure!(
            source.len() <= 256 * 1024 * 1024,
            "Input exceeds the 256 MiB worker transfer budget"
        );
        let header = Request {
            settings: settings.try_into()?,
            length: source.len(),
            capture: capture.as_ref().map(|set| set.mode),
        };
        let mut frame = facet_json::to_string(&header)?.into_bytes();
        frame.push(b'\n');
        frame.try_reserve_exact(source.len())?;
        for block in source.chunks(256 * 1024) {
            cancel.bail_if_cancelled()?;
            frame.extend_from_slice(block);
        }
        progress(if self.launch.export_only() {
            "sending synthetic decoder outputs"
        } else {
            "sending image"
        })?;
        let tx = self
            .send
            .as_ref()
            .ok_or_else(|| eyre!("Reference session closed"))?;
        tx.try_send(frame)
            .map_err(|err| eyre!("Resident input channel unavailable: {err}"))?;
        loop {
            self.lease.monitor(cancel)?;
            match self.frames.recv_timeout(Duration::from_millis(125)) {
                Ok(result) => {
                    let (mut event, bytes) = result.wrap_err_with(|| self.diagnostic.message())?;
                    if let Some(error) = event.error {
                        bail!("Reference error: {error}");
                    }
                    if let Some(part) = event.trace_part {
                        let trace = capture
                            .as_deref_mut()
                            .ok_or_else(|| eyre!("Unsolicited reference capture"))?;
                        progress(&format!("checking {}", part.name))?;
                        trace.push(part, bytes, cancel)?;
                        continue;
                    }
                    if event.phase == "result" {
                        if self.launch.export_only() {
                            self.validate_export(&mut event.gpu_stages, cancel)?;
                        }
                        tracing::info!(stages=?event.stages,warm=?event.warm,worker_ms=?event.worker_ms,"Reference generation finished");
                        return Ok(Artifact {
                            bytes,
                            warm: event.warm,
                            reused_decode: None,
                            reused_index: None,
                            reused_surface: None,
                            postprocess: None,
                            export_timing: None,
                            worker_ms: event.worker_ms,
                            stage_seconds: event.stages,
                            gpu_stages: event.gpu_stages,
                        });
                    }
                    if let Some(reserved) = event.gate_reserved_mib {
                        self.lease.before_stage(
                            settings,
                            &event.phase,
                            (event.phase != "initializing CUDA").then_some(reserved),
                            cancel,
                        )?;
                        tx.try_send(b"proceed\n".to_vec()).map_err(|error| {
                            eyre!("Reference gate channel unavailable: {error}")
                        })?;
                    }
                    progress(&event.phase)?;
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    bail!(
                        "Lost the reference output channel. {}",
                        self.diagnostic.message()
                    );
                }
            }
        }
    }
    fn validate_export(
        &mut self,
        stages: &mut [GpuStageMemory],
        cancel: &CancellationScope,
    ) -> Result<()> {
        let expected = [
            "export",
            "remesh",
            "simplify",
            "uv_unwrap",
            "bake",
            "encode_write",
        ];
        ensure!(
            stages.len() == expected.len()
                && stages.iter().zip(expected).all(|(s, name)| s.stage == name
                    && s.allocator_ceiling_mib == Some(GpuAdmission::EXPORT_CAP_MIB)),
            "Missing or unexpected stages in weight-free replay"
        );
        stages[0].board = Some(self.lease.observe(cancel)?);
        ensure!(stages[0].valid(), "Invalid export replay evidence");
        Ok(())
    }

    pub(super) fn stop(&mut self) -> Result<()> {
        if self.stopped {
            return Ok(());
        }
        self.send.take();
        // Cleanup is owed even after the requesting scope was cancelled. Stop only our
        // random container name, including a final check after the attached client exits.
        CancellationToken::new().with_scope(|cleanup| -> Result<()> {
            let start = Instant::now();
            let mut final_pass = false;
            loop {
                let mut command = self.machine.command();
                command.args(["stop", "--ignore", "--time", "2", &self.name]);
                let result = probe(&mut command, &cleanup, Duration::from_secs(9));
                if final_pass {
                    result.wrap_err_with(|| format!("Could not confirm stop for {}", self.name))?;
                    break;
                }
                if let Err(error) = result {
                    tracing::warn!(%error,"Retrying scoped Podman stop");
                }
                if self.child.try_wait()?.is_some() {
                    final_pass = true;
                } else if start.elapsed() >= Duration::from_secs(30) {
                    self.child.kill()?;
                    self.child.wait()?;
                    final_pass = true;
                } else {
                    thread::sleep(Duration::from_millis(250));
                }
            }
            self.stopped = true;
            Ok(())
        })
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Err(error) = self.stop() {
            tracing::error!(%error,container=%self.name,"Unconfirmed reference worker cleanup");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::receive;
    use eyre::Result;
    use std::sync::mpsc;
    #[test]
    fn reads_real_frame_layout_and_counts_only_explicit_metadata() -> Result<()> {
        let mut wire=br#"{"phase":"preprocess","gate_reserved_mib":16500}
{"phase":"result","length":28,"worker_ms":274,"warm":true,"stages":{"compute":0.125,"export":0.02},"stats":{"structure_voxels":5},"gpu_stages":[{"stage":"compute","reserved_before_bytes":90,"peak_reserved_bytes":120,"incremental_reserved_bytes":30,"allocated_before_bytes":64,"peak_allocated_bytes":119}]}
"#.to_vec();
        let bytes = (0_u8..28).collect::<Vec<_>>();
        wire.extend_from_slice(&bytes);
        let (tx, rx) = mpsc::sync_channel(3);
        let _ = receive(wire.as_slice(), &tx).expect_err("stream ended after the complete frame");
        let (phase, payload) = rx.try_recv()??;
        assert_eq!(payload, Vec::<u8>::new());
        assert_eq!(phase.phase, "preprocess");
        assert_eq!(phase.warm, None);
        assert_eq!(phase.gate_reserved_mib, Some(16_500));
        let (result, payload) = rx.try_recv()??;
        assert_eq!(result.phase, "result");
        assert_eq!(result.warm, Some(true));
        assert_eq!(result.worker_ms, Some(274));
        assert_eq!(result.gpu_stages[0].incremental_reserved_bytes, 30);
        assert!((result.stages["compute"] - 0.125).abs() < 1e-10);
        assert_eq!(payload, bytes);
        Ok(())
    }
    #[test]
    fn rejects_truncation_bounds_and_ambiguous_records() {
        for message in [
            r#"{"phase":"result"}"#,
            r#"{"phase":"loading","gate_reserved_mib":-1}"#,
            r#"{"phase":"error","error":"reason","gate_reserved_mib":10}"#,
            r#"{"phase":"result","length":12}"#,
            r#"{"phase":"result","length":536870913}"#,
            r#"{"phase":"result","length":28}"#,
            r#"{"phase":"loading","length":99}"#,
            r#"{"phase":"caddy trace","length":28}"#,
            r#"{"phase":"caddy trace","length":268435456,"trace_part":{"name":"structure","shape":[32,4096],"dtype":"torch.float32","size":268435456,"sha256":"invalid","torch_version":"2.11.0+cu128"}}"#,
            r#"{"phase":"result","length":28,"trace_part":{"name":"x","shape":[1],"dtype":"x","size":1,"sha256":"invalid","torch_version":"2.11.0+cu128"}}"#,
            r#"{"phase":"loading","stages":{"bad":-1.5}}"#,
            r#"{"phase":"loading","gpu_stages":[{"stage":"x","reserved_before_bytes":0,"peak_reserved_bytes":0,"incremental_reserved_bytes":0,"allocated_before_bytes":0,"peak_allocated_bytes":0}]}"#,
            r#"{"phase":"result","length":28,"gpu_stages":[{"stage":"x","reserved_before_bytes":8,"peak_reserved_bytes":24,"incremental_reserved_bytes":17,"allocated_before_bytes":1,"peak_allocated_bytes":4}]}"#,
            "not JSON",
        ] {
            let (tx, rx) = mpsc::sync_channel(2);
            let _ = receive(format!("{message}\n").as_bytes(), &tx).expect_err("incomplete record");
            let _ = rx.try_recv().expect_err("malformed record exposed");
        }
    }
}
