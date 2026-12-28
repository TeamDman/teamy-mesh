use super::Weights;
use eyre::Result;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// Cast a projection once per layer. Reuse it for every chunk, then free the
/// expanded weights before entering the next block.
pub(super) struct Projection {
    weight: Tensor,
    bias: Option<Tensor>,
}
impl Projection {
    pub(super) fn new(weights: &Weights, name: &str, bias: bool, kind: Kind) -> Result<Self> {
        let weight = weights.get(&format!("{name}.weight"))?.f_to_kind(kind)?;
        let bias = bias
            .then(|| -> Result<Tensor> {
                Ok(weights.get(&format!("{name}.bias"))?.f_to_kind(kind)?)
            })
            .transpose()?;
        Ok(Self { weight, bias })
    }
    pub(super) fn apply(&self, input: &Tensor) -> Result<Tensor> {
        Ok(input.f_linear(&self.weight, self.bias.as_ref())?)
    }
    pub(super) fn sequence(&self, input: &Tensor, cancel: &CancellationScope) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        let (batch, tokens, _) = input.size3()?;
        if tokens <= 4096 {
            return self.apply(input);
        }
        let output = Tensor::f_zeros(
            [batch, tokens, self.weight.size2()?.0],
            (input.f_kind()?, Device::Cpu),
        )?;
        for at in (0..tokens).step_by(1024) {
            cancel.bail_if_cancelled()?;
            let n = (tokens - at).min(1024);
            let part = self.apply(&input.f_narrow(1, at, n)?)?;
            output.f_narrow(1, at, n)?.f_copy_(&part)?;
        }
        Ok(output)
    }
}
