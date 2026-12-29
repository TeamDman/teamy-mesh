//! Join observed rows in the original logical order on the CPU. Only the
//! first measured block retains copies. The uninstrumented path allocates
//! no diagnostic tensors and never publishes private activations.
use super::operator_probe::Recorder;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::collections::BTreeMap;
use tch::Device;
use tch::Tensor;

pub(super) struct TracePages<'a> {
    trace: Recorder<'a>,
    pages: BTreeMap<&'static str, Vec<Tensor>>,
}

impl<'a> TracePages<'a> {
    pub(super) fn new(trace: Recorder<'a>) -> Self {
        Self {
            trace,
            pages: BTreeMap::new(),
        }
    }

    pub(super) fn record(&mut self, label: &'static str, value: &Tensor) -> Result<()> {
        if self.trace.observing() {
            let page = value.f_to_device(Device::Cpu)?.f_contiguous()?;
            self.pages.entry(label).or_default().push(page);
        }
        Ok(())
    }

    pub(super) fn take(&mut self, name: &str) -> Result<Tensor> {
        let parts = self
            .pages
            .remove(name)
            .ok_or_else(|| eyre!("Missing {name} pages"))?;
        ensure!(!parts.is_empty(), "Empty diagnostic");
        Ok(Tensor::f_cat(&parts, 1)?)
    }

    pub(super) fn publish(&mut self, names: &[&str]) -> Result<()> {
        if self.trace.observing() {
            for name in names {
                let value = self.take(name)?;
                self.trace.record(name, &value)?;
            }
        }
        Ok(())
    }

    pub(super) fn publish_cross(
        mut self,
        key: &Tensor,
        value: &Tensor,
        project: impl Fn(&Tensor, i64) -> Result<Tensor>,
    ) -> Result<()> {
        if !self.trace.observing() {
            return Ok(());
        }
        self.publish(&[
            "self-output",
            "self-residual",
            "norm-2",
            "cross-q-proj",
            "cross-kv",
        ])?;
        let query = self.take("cross-q")?;
        self.trace.record("cross-q", &query)?;
        self.publish(&["cross-k"])?;
        let heads = self.take("cross-heads")?;
        self.trace.record_with_backend(
            "cross-heads",
            &heads,
            Some("warp-21"),
            Some([&query.f_transpose(1, 2)?, key, value]),
        )?;
        self.publish(&["cross-output", "cross-residual", "norm-3"])?;
        let input = self.take("mlp-input")?;
        self.trace.record("mlp-input", &input)?;
        self.publish(&["mlp-output"])?;
        self.trace.projections(|rows| project(&input, rows))?;
        ensure!(self.pages.is_empty(), "Unpublished diagnostic pages");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Kind;

    #[test]
    fn partial_tail_follows_the_first_page_and_absent_observers_retain_nothing() -> Result<()> {
        let mut recorder = TracePages::new(Recorder::default());
        let data = Tensor::f_arange(29, (Kind::Float, Device::Cpu))?.f_view([1, 29, 1])?;
        recorder.record("rows", &data)?;
        assert!(recorder.pages.is_empty());
        recorder.pages.insert("rows", data.f_split(16, 1)?);
        assert!(recorder.take("rows")?.f_equal(&data)?);
        let _ = recorder
            .take("rows")
            .expect_err("pages were already consumed");
        Ok(())
    }
}
