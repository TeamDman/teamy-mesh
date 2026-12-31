use super::super::super::cuda_pass::CudaPass;
use super::super::trace::Trace;
use super::LOW;
use super::bank::Bank;
use super::embedding;
use super::rotary::Rotary;
use super::schedule::Schedule;
use super::streams::Streams;
use eyre::Result;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct Prediction<'a> {
    pub(super) bank: &'a Bank,
    pub(super) pass: &'a CudaPass,
    pub(super) rope: Rotary,
    pub(super) condition: Tensor,
    pub(super) control: Tensor,
    pub(super) cancel: &'a CancellationScope,
}
impl Prediction<'_> {
    pub(super) fn guided(
        &self,
        latent: &Tensor,
        step: &Tensor,
        mut trace: Option<&mut Trace<'_>>,
    ) -> Result<Tensor> {
        let shared = &self.bank.shared;
        let model_input = Tensor::f_cat(&[latent, &self.control], 1)?;
        let time = embedding::time(shared, step)?;
        let patches = embedding::patch(shared, &model_input)?;
        let mut positive = Streams::new(shared, &self.condition, &patches)?;
        let mut negative = Streams::new(shared, &self.condition.f_zeros_like()?, &patches)?;
        drop(patches);
        if let Some(log) = &mut trace {
            log.record("time_embed", &time, false, self.cancel)?;
            positive.capture(log, None, self.cancel)?;
        }
        for block in 0..28 {
            let weights = self.bank.block(block, self.pass, self.cancel)?;
            let parts = weights
                .linear(&time, "norm1.linear", true, LOW)?
                .f_reshape([12, 1, 4096])?;
            positive.block(&weights, &parts, &self.rope, self.cancel)?;
            self.pass.block(self.cancel)?;
            negative.block(&weights, &parts, &self.rope, self.cancel)?;
            self.pass.block(self.cancel)?;
            if matches!(block, 0 | 13 | 27)
                && let Some(log) = &mut trace
            {
                positive.capture(log, Some(block), self.cancel)?;
            }
        }
        let positive = positive.output(shared, &time)?;
        let negative = negative.output(shared, &time)?;
        let guided = Schedule::guide(&positive, &negative)?;
        if let Some(log) = trace {
            log.record("positive", &positive, false, self.cancel)?;
            log.record("negative", &negative, false, self.cancel)?;
            log.record("guided", &guided, false, self.cancel)?;
        }
        Ok(guided)
    }
}
