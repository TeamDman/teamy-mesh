//! One local, verified Turbo file shared by the four samplers in an
//! explicitly selected CUDA session. Pending tensors remain on CPU.
//! Only the active pass owns a device copy. No parameter data is written.
use super::Weights;
use super::cuda_pass::CudaPass;
use super::cuda_stage::CudaStage;
use super::runtime::available_memory;
use super::session_scope;
use crate::model::DecodeTarget;
use crate::model::Role;
use crate::model::Stage;
use crate::sdk::Configuration;
use crate::sdk::FlowTransfer;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::array::from_fn;
use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::mem::replace;
use std::rc::Rc;
use tch::Device;
use tch::Kind;
use teamy_cancellation::CancellationScope;

const START: u64 = 24 << 30;
const RELEASE: u64 = 12 << 30;
const FLOWS: [Stage; 4] = [
    Stage::Structure,
    Stage::Shape512,
    Stage::Shape1024,
    Stage::Texture,
];

pub(super) const fn prefix(stage: Stage) -> &'static str {
    match stage {
        Stage::Structure => "model.structure_model.",
        Stage::Shape512 => "model.img2shape_512.",
        Stage::Shape1024 => "model.img2shape.",
        Stage::Texture => "model.shape2txt.",
    }
}

struct Pending {
    config: Configuration,
    groups: [Option<Weights>; 4],
    bytes: [u64; 4],
}

impl Pending {
    fn split(source: Weights, config: &Configuration, cancel: &CancellationScope) -> Result<Self> {
        let report = source.report;
        ensure!(
            report.role == Role::Turbo
                && report.file_bytes == FlowTransfer::FILE
                && report.verified_sha256.as_ref() == Some(&report.expected_sha256)
                && report.tensors == 2560
                && report.dtype == "BF16",
            "Expected a completely verified Turbo file"
        );
        let mut partition = from_fn::<_, 4, _>(|_| HashMap::with_capacity(640));
        for (i, (name, tensor)) in source.tensors.into_iter().enumerate() {
            if i.is_multiple_of(32) {
                cancel.bail_if_cancelled()?;
            }
            let (group, key) = FLOWS
                .iter()
                .enumerate()
                .find_map(|(j, &stage)| name.strip_prefix(prefix(stage)).map(|k| (j, k)))
                .ok_or_else(|| eyre!("Unknown Turbo tensor group"))?;
            ensure!(
                !key.is_empty()
                    && tensor.device() == Device::Cpu
                    && tensor.f_kind()? == Kind::BFloat16,
                "Invalid host flow tensor"
            );
            ensure!(
                partition[group].insert(key.to_owned(), tensor).is_none(),
                "Duplicate flow tensor"
            );
        }
        let groups = partition.map(|tensors| {
            Some(Weights {
                report: report.clone(),
                tensors,
            })
        });
        let mut bytes = [0; 4];
        for (i, w) in groups.iter().enumerate() {
            let network = w.as_ref().ok_or_else(|| eyre!("Missing sampler"))?;
            bytes[i] = network.payload_bytes()?;
            let expected = [
                FlowTransfer::STRUCTURE,
                FlowTransfer::SHAPE,
                FlowTransfer::SHAPE,
                FlowTransfer::TEXTURE,
            ][i];
            ensure!(
                network.len() == 640 && bytes[i] == expected,
                "Incorrect Turbo prefix payload"
            );
        }
        ensure!(
            bytes.iter().sum::<u64>() + report.header_bytes == report.file_bytes,
            "Incomplete host parameters"
        );
        Ok(Self {
            config: config.clone(),
            groups,
            bytes,
        })
    }

    fn skip(&mut self, n: usize) {
        for (entry, size) in self.groups.iter_mut().zip(&mut self.bytes).take(n) {
            *entry = None;
            *size = 0;
        }
    }

    fn claim(&mut self, config: &Configuration, stage: Stage) -> Result<Weights> {
        ensure!(
            self.config == *config,
            "The parameter source changed mid-session"
        );
        let index = FLOWS
            .iter()
            .position(|&s| s == stage)
            .ok_or_else(|| eyre!("Missing flow slot"))?;
        self.skip(index);
        self.bytes[index] = 0;
        self.groups[index]
            .take()
            .ok_or_else(|| eyre!("Repeated flow parameter request"))
    }

    fn retained(&self) -> u64 {
        self.bytes.iter().sum()
    }
}

// CUDA commands execute on one thread under its common GPU lease.
// The presence of an owner and the presence of a cache are independent.
struct Owner {
    pending: Option<Pending>,
}
thread_local! {
    static CURRENT:RefCell<Option<Owner>>=const{RefCell::new(None)};
}

pub(super) struct Session(PhantomData<Rc<()>>);

impl Session {
    pub(super) fn open() -> Result<Self> {
        CURRENT.with_borrow_mut(|state| {
            ensure!(
                state.is_none(),
                "A parameter session already owns this thread"
            );
            *state = Some(Owner { pending: None });
            Ok(Self(PhantomData))
        })
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        CURRENT.with_borrow_mut(|current| *current = None);
    }
}

pub(super) fn retained() -> u64 {
    CURRENT.with_borrow(|current| {
        current
            .as_ref()
            .and_then(|owner| owner.pending.as_ref())
            .map_or(0, Pending::retained)
    })
}

pub(super) fn check_read_memory() -> Result<()> {
    ensure!(
        available_memory()? >= RELEASE,
        "Available RAM or Windows commit fell below 12 GiB while reading the session weights"
    );
    Ok(())
}

pub(super) fn watch() -> Result<()> {
    if retained() != 0 && available_memory()? < RELEASE {
        CURRENT.with_borrow_mut(|current| {
            if let Some(owner) = current {
                owner.pending = None;
            }
        });
        tracing::info!("Dropped unused CPU flow tensors under host memory pressure");
    }
    Ok(())
}

pub(super) fn advance(stage: CudaStage) -> Result<()> {
    watch()?;
    let consumed = match stage {
        CudaStage::Dino | CudaStage::Flow(Stage::Structure) => 0,
        CudaStage::DecodeStructure | CudaStage::Flow(Stage::Shape512) => 1,
        CudaStage::Decode(DecodeTarget::Cascade) | CudaStage::Flow(Stage::Shape1024) => 2,
        CudaStage::Decode(DecodeTarget::Surface) | CudaStage::Flow(Stage::Texture) => 3,
        CudaStage::Decode(DecodeTarget::Texture) => 4,
    };
    CURRENT.with_borrow_mut(|current| {
        if let Some(bank) = current.as_mut().and_then(|owner| owner.pending.as_mut()) {
            bank.skip(consumed);
        }
    });
    Ok(())
}

fn exchange(next: Option<Pending>) -> Result<Option<Pending>> {
    CURRENT.with_borrow_mut(|current| {
        let slot = current
            .as_mut()
            .ok_or_else(|| eyre!("No supervised parameter session"))?;
        Ok(replace(&mut slot.pending, next))
    })
}

pub(super) fn load(
    config: &Configuration,
    stage: Stage,
    observe: impl FnMut(&Progress),
    pass: &CudaPass,
    cancel: &CancellationScope,
) -> Result<(Weights, u64)> {
    cancel.bail_if_cancelled()?;
    ensure!(
        session_scope::active(stage.into())?,
        "Missing active CUDA pass"
    );
    watch()?;
    let (mut bank, read) = if let Some(pending) = exchange(None)? {
        (pending, 0)
    } else if stage == Stage::Structure && available_memory()? >= START {
        // No tensor can be consumed until the entire file matches its
        // pinned digest, including the bytes for the other three networks.
        let all = Weights::load_on(config, Role::Turbo, "", observe, Some(pass), cancel)?;
        check_read_memory()?;
        let bytes = all.report.file_bytes;
        (Pending::split(all, config, cancel)?, bytes)
    } else {
        let single = Weights::load_on(
            config,
            Role::Turbo,
            prefix(stage),
            observe,
            Some(pass),
            cancel,
        )?;
        let bytes = single.report.file_bytes;
        return Ok((single, bytes));
    };
    let weights = bank.claim(config, stage)?;
    if bank.retained() != 0 {
        ensure!(
            exchange(Some(bank))?.is_none(),
            "Unexpected concurrent parameter owner"
        );
    }
    Ok((weights, read))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::TextureCache;
    use std::path::PathBuf;
    use tch::Tensor;
    use teamy_cancellation::CancellationToken;
    fn rejected<T>(result: &Result<T>) -> Result<()> {
        match result {
            Err(_) => Ok(()),
            Ok(_) => Err(eyre!("Expected operation to fail")),
        }
    }
    fn config() -> Configuration {
        Configuration {
            machine: None,
            weights: PathBuf::from("test"),
            dino: PathBuf::from("unused"),
            kandinsky_root: None,
            texture_cache: TextureCache::default(),
        }
    }

    // Large logical tensors share one scalar with zero strides. No
    // checkpoint data, GPU or large storage is involved in these tests.
    fn synthetic() -> Result<Weights> {
        let scalar = Tensor::f_zeros([1], (Kind::BFloat16, Device::Cpu))?;
        let mut tensors = HashMap::new();
        for (stage, size) in FLOWS.into_iter().zip([
            FlowTransfer::STRUCTURE,
            FlowTransfer::SHAPE,
            FlowTransfer::SHAPE,
            FlowTransfer::TEXTURE,
        ]) {
            for i in 0..640 {
                let length = if i == 639 {
                    i64::try_from(size / 2)? - 639
                } else {
                    1
                };
                let _ = tensors.insert(
                    format!("{}block-{i}", prefix(stage)),
                    scalar.f_expand([length], true)?,
                );
            }
        }
        let mut weights = Weights::synthetic(tensors);
        weights.report.file_bytes = FlowTransfer::FILE;
        weights.report.header_bytes = 317_120;
        weights.report.dtype = "BF16".into();
        weights.report.expected_sha256 = "test-only".into();
        weights.report.verified_sha256 = Some("test-only".into());
        Ok(weights)
    }

    #[test]
    fn a_session_consumes_each_prefix_once_even_on_retry() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let config = config();
            let mut bank = Pending::split(synthetic()?, &config, &cancel)?;
            assert_eq!(bank.retained(), FlowTransfer::FILE - 317_120);
            let mut other = config.clone();
            other.weights.push("changed");
            let mismatch = bank.claim(&other, Stage::Structure);
            rejected(&mismatch)?;
            let first = bank.claim(&config, Stage::Structure)?;
            assert_eq!(first.len(), 640);
            assert_eq!(first.payload_bytes()?, FlowTransfer::STRUCTURE);
            assert_eq!(first.get("block-639")?.f_kind()?, Kind::BFloat16);
            let next = bank.claim(&config, Stage::Shape1024)?;
            assert_eq!(next.payload_bytes()?, FlowTransfer::SHAPE);
            assert_eq!(bank.retained(), FlowTransfer::TEXTURE);
            let duplicate = bank.claim(&config, Stage::Shape1024);
            rejected(&duplicate)?;
            let last = bank.claim(&config, Stage::Texture)?;
            assert_eq!(last.payload_bytes()?, FlowTransfer::TEXTURE);
            assert_eq!(bank.retained(), 0);
            Ok(())
        })
    }

    #[test]
    fn pending_weights_cannot_outlive_the_supervised_scope() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let owner = Session::open()?;
            rejected(&Session::open())?;
            let bank = Pending::split(synthetic()?, &config(), &cancel)?;
            assert!(exchange(Some(bank))?.is_none());
            assert_eq!(retained(), FlowTransfer::FILE - 317_120);
            drop(owner);
            assert_eq!(retained(), 0);
            rejected(&exchange(None))?;
            let mut incomplete = synthetic()?;
            incomplete.report.verified_sha256 = None;
            rejected(&Pending::split(incomplete, &config(), &cancel))?;
            cancel.request_cancel("stop splitting");
            rejected(&Pending::split(synthetic()?, &config(), &cancel))?;
            Ok(())
        })
    }
}
