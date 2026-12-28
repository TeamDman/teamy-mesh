//! Submit to an already selected local Mesh profile with the typed SDK.
//! `cargo run --offline --no-default-features --example local_job -- inspect sample.glb`
//! `cargo run --offline --no-default-features --example local_job -- generate sample.png`
use eyre::Result;
use eyre::bail;
use eyre::ensure;
use eyre::eyre;
use std::env;
use std::io::Write;
use std::io::stderr;
use std::io::stdout;
use std::thread;
use std::time::Duration;
use teamy_cancellation::CancellationToken;
use teamy_cancellation::CtrlCHandler;
use teamy_mesh::sdk::Client;
use teamy_mesh::sdk::JobState;
use teamy_mesh::sdk::Request;
use teamy_mesh::sdk::Settings;

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let usage = || eyre!("Expected inspect MESH.glb or generate IMAGE.png");
    let action = args.next().ok_or_else(usage)?;
    let input = args.next().ok_or_else(usage)?;
    ensure!(args.next().is_none(), "Unexpected extra arguments");
    let token = CtrlCHandler::default().install()?;
    let client = Client::local()?;
    let request = if action == "inspect" {
        Request::inspect(input)
    } else if action == "generate" {
        let backend = client.worker_status()?.backend;
        Request::generate(input, Settings::default().for_backend(backend))
    } else {
        return Err(usage());
    };
    token.with_scope(|scope| {
        let mut job = client.submit(request, &scope)?;
        writeln!(stderr().lock(), "Mesh accepted {}", job.id)?;
        let mut cancelling = false;
        let mut previous = String::new();
        while !job.state.terminal() {
            if scope.is_cancelled() && !cancelling {
                // The accepted job belongs to the worker. Send its cancellation
                // request even after the caller's own scope has been cancelled.
                CancellationToken::new().with_scope(|stop| client.cancel(&job.id, &stop))?;
                cancelling = true;
            }
            let progress = job.stage_progress.as_ref().unwrap_or(&job.progress);
            let line = format!("{}   {}", job.stage, progress.label());
            if previous != line {
                writeln!(stderr().lock(), "{line}")?;
                previous = line;
            }
            thread::sleep(Duration::from_millis(250));
            job = client.status(&job.id)?;
        }
        if job.state != JobState::Succeeded {
            if let Some(ref saved) = job.result {
                writeln!(stderr().lock(), "Retained {}", saved.path.display())?;
            }
            bail!(
                "{} ended with {} ({:?})",
                job.id,
                job.state.name(),
                job.error
            );
        }
        let result = client.result(&job.id)?;
        if !result.review.is_empty() {
            writeln!(stderr().lock(), "Review {:?}", result.review)?;
        }
        writeln!(stdout().lock(), "{}", result.path.display())?;
        Ok(())
    })
}
