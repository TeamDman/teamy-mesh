use super::launch::Launch;
use super::machine::Machine;
use super::session::Session;
use crate::sdk::Client;
use crate::sdk::Configuration;
use crate::sdk::JobSpec;
use crate::sdk::Variant;
use crate::worker::Artifact;
use crate::worker::Reporter;
use eyre::Result;
use eyre::WrapErr;
use eyre::eyre;
use std::time::Duration;
use teamy_cancellation::CancellationScope;

/// A single resident instance. Changing weights closes the previous container first.
pub(crate) struct Runtime {
    client: Client,
    machine: Machine,
    config: Configuration,
    session: Option<Session>,
    unconfirmed: Option<String>,
}

impl Runtime {
    pub(crate) fn discover(client: &Client, cancel: &CancellationScope) -> Result<Self> {
        let config = client.configuration()?;
        let machine = Machine::discover(&config, cancel)?;
        if let Err(turbo) = config.validate(Variant::Turbo) {
            config
                .validate(Variant::Stock)
                .wrap_err_with(|| format!("Turbo also unavailable: {turbo:#}"))?;
        }
        Ok(Self {
            client: client.clone(),
            machine,
            config,
            session: None,
            unconfirmed: None,
        })
    }
    pub(crate) fn loaded(&self) -> Option<Variant> {
        self.session.as_ref().map(Session::variant)
    }
    pub(crate) fn unconfirmed(&self) -> Option<&str> {
        self.unconfirmed.as_deref()
    }

    pub(crate) fn idle(
        &mut self,
        elapsed: Duration,
        idle_seconds: u64,
        cancel: &CancellationScope,
    ) -> Result<()> {
        if let Some(issue) = &self.unconfirmed {
            eyre::bail!("Reference retired after an unconfirmed stop: {issue}");
        }
        if let Some(session) = self.session.as_mut() {
            if idle_seconds > 0 && elapsed >= Duration::from_secs(idle_seconds) {
                tracing::info!("Idle limit reached, releasing Mesh weights");
                self.shutdown()?;
            } else if let Err(error) = session.monitor(cancel) {
                tracing::warn!(%error,"Releasing idle GPU worker");
                self.shutdown()?;
            }
        }
        Ok(())
    }
    pub(crate) fn generate(
        &mut self,
        spec: &JobSpec,
        source: &[u8],
        reporter: &Reporter,
        cancel: &CancellationScope,
    ) -> Result<Artifact> {
        let variant = spec.settings.variant;
        if self.loaded() != Some(variant) {
            self.shutdown()?;
            reporter.stage("checking GPU availability")?;
            self.session = Some(Session::start(
                &self.client,
                &self.machine,
                &self.config,
                spec.settings,
                Launch::Inference(None),
                cancel,
            )?);
        }
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| eyre!("Missing inference session"))?;
        let outcome = session.run(spec.settings, source, reporter, cancel);
        if let Err(error) = &outcome {
            self.shutdown()
                .wrap_err_with(|| format!("Worker cleanup after {error:#}"))?;
        }
        outcome
    }
    pub(crate) fn shutdown(&mut self) -> Result<()> {
        if let Some(session) = self.session.as_mut() {
            if let Err(issue) = session.stop() {
                self.unconfirmed = Some(format!("{issue:#}"));
                return Err(issue);
            }
            self.session = None;
        }
        self.unconfirmed = None;
        Ok(())
    }
}
