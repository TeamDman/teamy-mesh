use std::io::Read;
use std::sync::Arc;
use std::sync::Mutex;

/// Drain stderr independently from framed stdout. Keep only a small tail of the
/// current container's diagnostics, including when there is no parent console.
#[derive(Default, Clone)]
pub(super) struct DiagnosticTail(Arc<Mutex<Vec<u8>>>);
const BUDGET: usize = 4096;
impl DiagnosticTail {
    pub(super) fn pump(&self, mut input: impl Read) {
        let mut buffer = [0; BUDGET];
        loop {
            let count = match input.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => n,
                Err(error) => {
                    tracing::warn!(%error,"Lost reference diagnostics");
                    break;
                }
            };
            if let Ok(mut tail) = self.0.lock() {
                let remove = (tail.len() + count).saturating_sub(BUDGET);
                tail.drain(..remove);
                tail.extend_from_slice(&buffer[..count]);
            }
        }
    }
    pub(super) fn message(&self) -> String {
        self.0
            .lock()
            .ok()
            .and_then(|bytes| {
                let text = String::from_utf8_lossy(&bytes);
                let line = text.lines().rev().find(|line| !line.trim().is_empty())?;
                let clean = line.chars().filter(|c| !c.is_control()).collect::<String>();
                Some(format!("Reference diagnostic: {clean}"))
            })
            .unwrap_or_else(|| {
                "Reference communication failed before a diagnostic was available".into()
            })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reports_last_nonempty_line_in_bounded_memory() {
        let mut bytes = vec![b'x'; BUDGET * 6];
        bytes.extend_from_slice(b"\nfailed\x01 to launch\r\n\n");
        let tail = DiagnosticTail::default();
        tail.pump(bytes.as_slice());
        assert_eq!(tail.message(), "Reference diagnostic: failed to launch");
        assert_eq!(tail.0.lock().unwrap().len(), BUDGET);
    }
}
