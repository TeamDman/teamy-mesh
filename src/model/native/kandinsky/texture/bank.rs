use super::super::super::cuda_pass::CudaPass;
use super::super::parameters::Parameters;
use super::GPU;
use super::LOW;
use super::paged::Paged;
use crate::model::kandinsky::Component;
use crate::sdk::Configuration;
use crate::sdk::Progress;
use crate::sdk::TextureTransfer;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::collections::HashMap;
use teamy_cancellation::CancellationScope;

/// Both guidance branches share the resident BF16 prefix. Deferred blocks
/// may be reused in spare host memory until this stage ends.
pub(super) struct Bank {
    pub(super) shared: Parameters,
    layers: Vec<Parameters>,
    paged: Paged,
}

fn empty() -> Parameters {
    Parameters {
        tensors: HashMap::new(),
    }
}

impl Bank {
    pub(super) fn load(
        config: &Configuration,
        steps: u16,
        pass: &CudaPass,
        notify: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut layers = (0..28).map(|_| empty()).collect::<Vec<_>>();
        let mut shared = empty();
        let mut paged = Paged::new(config.texture_cache, steps);
        for shard in 1..=3 {
            let name =
                format!("transformer/diffusion_pytorch_model-{shard:05}-of-00003.safetensors");
            let (part, file, delayed) = Parameters::load_select(
                config,
                Component::Texture,
                &name,
                cancel,
                &mut *notify,
                Paged::defer,
                Some(pass),
            )?;
            paged.add(file, delayed)?;
            for (key, value) in part.tensors {
                cancel.bail_if_cancelled()?;
                ensure!(
                    value.kind() == LOW && value.device() == GPU,
                    "Expected resident BF16 texture parameters"
                );
                let (target, key) = if let Some(suffix) = key.strip_prefix("transformer_blocks.") {
                    let (index, field) = suffix
                        .split_once('.')
                        .ok_or_else(|| eyre!("Invalid layer key"))?;
                    let layer = layers
                        .get_mut(index.parse::<usize>()?)
                        .ok_or_else(|| eyre!("Unrecognized texture layer"))?;
                    (layer, field.to_owned())
                } else {
                    (&mut shared, key)
                };
                ensure!(
                    target.tensors.insert(key, value).is_none(),
                    "Repeated texture key"
                );
            }
        }
        ensure!(
            shared.tensors.len() == 16
                && layers
                    .iter()
                    .enumerate()
                    .all(|(i, layer)| layer.tensors.len() + paged.count(i) == 14),
            "Incomplete texture transformer"
        );
        paged.verify()?;
        Ok(Self {
            shared,
            layers,
            paged,
        })
    }

    pub(super) fn traffic(&self) -> Result<TextureTransfer> {
        self.paged.traffic()
    }

    pub(super) fn block(
        &self,
        index: usize,
        pass: &CudaPass,
        cancel: &CancellationScope,
    ) -> Result<Parameters> {
        pass.monitor(cancel)?;
        let mut out = empty();
        for (name, value) in &self.layers[index].tensors {
            out.tensors.insert(name.clone(), value.shallow_clone());
        }
        self.paged.transfer(index, &mut out, pass, cancel)?;
        Ok(out)
    }
}
