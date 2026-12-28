use eyre::Result;
use eyre::WrapErr;
use eyre::bail;
use eyre::ensure;
use std::io::Read;
use std::process::Command;
use std::process::Stdio;
use std::thread;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

pub(super) fn hidden(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000)
    };
    command
}

/// Small status queries only. Never use this buffered path for an inference result.
pub(super) fn probe(
    command: &mut Command,
    cancel: &CancellationScope,
    budget: Duration,
) -> Result<String> {
    cancel.bail_if_cancelled()?;
    let name = command.get_program().to_string_lossy().into_owned();
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .wrap_err_with(|| format!("Starting {name}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| eyre::eyre!("No status stdout"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| eyre::eyre!("No status stderr"))?;
    let out = thread::spawn(move || drain(stdout));
    let err = thread::spawn(move || drain(stderr));
    let start = Instant::now();
    while child.try_wait()?.is_none() {
        if start.elapsed() > budget || cancel.is_cancelled() {
            if let Err(e) = child.kill() {
                tracing::warn!(%e,"Could not end own status probe");
            }
            child.wait()?;
            cancel.bail_if_cancelled()?;
            bail!("Status probe {name} exceeded {budget:?}");
        }
        thread::sleep(Duration::from_millis(25));
    }
    let status = child.wait()?;
    let stdout = out
        .join()
        .map_err(|panic| eyre::eyre!("Lost status stdout: {panic:?}"))??;
    let stderr = err
        .join()
        .map_err(|panic| eyre::eyre!("Lost status stderr: {panic:?}"))??;
    ensure!(
        status.success(),
        "{name} probe exited {status}: {}",
        String::from_utf8_lossy(&stderr).trim()
    );
    Ok(String::from_utf8(stdout)?.trim().to_owned())
}
fn drain(mut reader: impl Read) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    let mut chunk = [0; 8192];
    loop {
        let n = reader.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        let room = (1024 * 1024usize).saturating_sub(result.len());
        result.extend_from_slice(&chunk[..room.min(n)]);
    }
    Ok(result)
}
