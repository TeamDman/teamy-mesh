//! A worker can take many seconds to report readiness or release its model.
//! Keep the window owner available for navigation, captures and shutdown.
use eyre::Result;
use eyre::eyre;
use std::thread::Builder;
use std::thread::JoinHandle;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;

pub(super) struct WorkerChange {
    stop: CancellationToken,
    thread: Option<JoinHandle<Result<String>>>,
}

impl WorkerChange {
    pub fn start(
        parent: &CancellationScope,
        work: impl FnOnce(&CancellationScope) -> Result<String> + Send + 'static,
    ) -> Result<Self> {
        parent.bail_if_cancelled()?;
        let stop = CancellationToken::new();
        let signal = stop.clone();
        let scope = parent.clone();
        let task = Builder::new().name("mesh-setup".into()).spawn(move || {
            let child = signal.clone();
            let _link = scope.register_listener(move |reason| child.request_cancel(reason));
            if scope.is_cancelled() {
                signal.request_cancel("Window closing");
            }
            signal.with_scope(|cancellation| {
                cancellation.bail_if_cancelled()?;
                work(&cancellation)
            })
        })?;
        Ok(Self {
            stop,
            thread: Some(task),
        })
    }

    pub fn poll(&mut self) -> Option<Result<String>> {
        if !self.thread.as_ref()?.is_finished() {
            return None;
        }
        Some(
            self.thread
                .take()?
                .join()
                .unwrap_or_else(|_| Err(eyre!("Worker control thread panicked"))),
        )
    }
}

impl Drop for WorkerChange {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.stop.request_cancel("Window owner closing");
            if thread.join().is_err() {
                tracing::error!("Worker control thread panicked while closing");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;
    use std::time::Instant;

    #[test]
    fn closing_joins_setup_and_leaves_the_parent_live() -> Result<()> {
        CancellationToken::new().with_scope(|parent| -> Result<()> {
            let (started, ready) = mpsc::channel();
            let (sent, received) = mpsc::channel();
            let mut task = WorkerChange::start(&parent, move |child| {
                // The token publishes intent before dispatching listeners. Keep this
                // registration alive until its callback finishes delivering the reason.
                let (notify, notice) = mpsc::channel();
                let _listen = child.register_listener(move |why| {
                    drop(notify.send(why.to_owned()));
                });
                started.send(())?;
                let reason = notice.recv_timeout(Duration::from_secs(3))?;
                assert_eq!(
                    child.cancellation_reason().as_deref(),
                    Some(reason.as_str())
                );
                sent.send(reason)?;
                child.bail_if_cancelled()?;
                Ok("unexpected completion".into())
            })?;
            ready.recv_timeout(Duration::from_secs(2))?;
            assert!(task.poll().is_none());
            drop(task);
            assert_eq!(received.try_recv()?, "Window owner closing");
            assert!(!parent.is_cancelled());
            Ok(())
        })
    }

    #[test]
    fn completion_is_reported_once() -> Result<()> {
        CancellationToken::new().with_scope(|parent| -> Result<()> {
            let mut task = WorkerChange::start(&parent, |_| Ok("Worker ready".into()))?;
            let since = Instant::now();
            let notice = loop {
                if let Some(value) = task.poll() {
                    break value?;
                }
                assert!(since.elapsed() < Duration::from_secs(2));
                thread::sleep(Duration::from_millis(5));
            };
            assert_eq!(notice, "Worker ready");
            assert!(task.poll().is_none());
            Ok(())
        })
    }
}
