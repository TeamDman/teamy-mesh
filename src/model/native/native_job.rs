use super::device_session::DeviceSession;
use crate::sdk::Progress;
use crate::sdk::Settings;
use crate::worker::Reporter;
use eyre::Result;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

pub(super) struct NativeJob<'a> {
    pub(super) root: &'a Path,
    pub(super) session: Option<RefCell<Option<DeviceSession>>>,
    pub(super) recovery: Option<&'a Path>,
    pub(super) input_sha256: &'a str,
    pub(super) settings: Settings,
    pub(super) reporter: &'a Reporter,
    pub(super) cancel: &'a CancellationScope,
    pub(super) seconds: BTreeMap<String, f64>,
}
impl NativeJob<'_> {
    pub(super) fn observe(&self) -> impl FnMut(&Progress) + '_ {
        |step| self.reporter.native(step, self.cancel)
    }
    pub(super) fn measure<T>(
        &mut self,
        key: &str,
        run: impl FnOnce(&Self) -> Result<T>,
    ) -> Result<T> {
        self.cancel.bail_if_cancelled()?;
        self.reporter.stage(key)?;
        let started = Instant::now();
        let value = run(self)?;
        self.seconds
            .insert(key.to_owned(), started.elapsed().as_secs_f64());
        Ok(value)
    }
}
